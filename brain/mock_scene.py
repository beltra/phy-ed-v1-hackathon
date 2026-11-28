"""Mock camera scene for testing without the arm: a recorded demo episode stands in for the table.

Before a skill the scene shows the default dataset's first top frame (all figurines on the
table). When a skill starts it replays that skill's own recording (the `dataset` of its
skills.yaml entry and its `mock_episode`, when it exists locally; the default dataset otherwise) over the mock
skill's duration, so the GUI shows the arm moving, then holds that episode's last frame
(object gone) for the camera check. After a plan ends and the brain stays idle for
reset_after_s, the scene resets to the default first frame.

Limit: consecutive skills come from different recordings, so the table jumps between them
(each skill starts from its own recording's initial layout, not from where the previous one
ended). Datasets are decoded in background threads and cached, never on the event thread.

It implements both the camera hub contract (latest()) and FrameSource (grab(), last_path).
"""

from __future__ import annotations

import threading
import time
from pathlib import Path

import cv2
import numpy as np
import pyarrow.dataset as pa_ds
import pyarrow.parquet as pq

from brain.events import Event, EventBus
from brain.frames import FRAMES_DIR, _encode_jpeg, save_jpeg
from brain.registry import Skill


def load_episode_jpegs(root: Path, episode: int, camera_key: str, stride: int) -> list[bytes]:
    row = None
    # Episode metadata spans several files; one may still be open (no footer) while recording.
    for path in sorted((root / "meta" / "episodes").glob("chunk-*/file-*.parquet")):
        try:
            rows = pq.read_table(path, columns=["episode_index", "data/chunk_index", "data/file_index"]).to_pylist()
        except (OSError, ValueError):
            continue
        row = next((r for r in rows if r["episode_index"] == episode), None)
        if row is not None:
            break
    if row is None:
        raise KeyError(f"episode {episode} not in {root}")
    data_file = root / "data" / f"chunk-{row['data/chunk_index']:03d}" / f"file-{row['data/file_index']:03d}.parquet"
    table = pa_ds.dataset(data_file).to_table(
        columns=["frame_index", camera_key], filter=pa_ds.field("episode_index") == episode
    )
    rows = sorted(zip(table.column("frame_index").to_pylist(), table.column(camera_key).to_pylist()))
    keep = rows[::stride]
    if keep[-1] is not rows[-1]:
        keep.append(rows[-1])
    out = []
    for _, img in keep:
        bgr = cv2.imdecode(np.frombuffer(img["bytes"], np.uint8), cv2.IMREAD_COLOR)
        out.append(_encode_jpeg(bgr))
    return out


class MockSceneHub:
    def __init__(
        self,
        dataset_root: str | Path,
        bus: EventBus,
        skills: dict[str, Skill],
        mock_speed: float,
        episode: int = 0,
        camera_key: str = "observation.images.top",
        stride: int = 3,
        reset_after_s: float = 20.0,
        frames_dir: Path = FRAMES_DIR,
        data_root: str | Path | None = None,
    ) -> None:
        self.default_root = Path(dataset_root)
        self.data_root = Path(data_root) if data_root is not None else self.default_root.parent
        self.episode = episode
        self.camera_key = camera_key
        self.stride = stride
        self.skills = skills
        self.mock_speed = mock_speed
        self.reset_after_s = reset_after_s
        self.frames_dir = frames_dir
        self.last_path: Path | None = None
        self._lock = threading.Lock()
        self._cache: dict[tuple[Path, int | None], list[bytes] | None] = {}
        self._loading: dict[tuple[Path, int | None], threading.Event] = {}
        self._default_key: tuple[Path, int | None] = (self.default_root, None)
        self._frames = self._load(self._default_key, wait=True) or []
        if not self._frames:
            raise RuntimeError(f"no frames in {self.default_root}")
        self._index = 0
        self._playing = False
        self._play_token = 0
        self._idle_since: float | None = None
        for skill in skills.values():
            self._start_load(self._key_for(skill))
        bus.subscribe(self._on_event)
        threading.Thread(target=self._reset_watch, name="mock-scene-reset", daemon=True).start()

    def _root_for(self, skill: Skill | None) -> Path:
        if skill is not None:
            root = self.data_root / skill.dataset
            if root.is_dir():
                return root
        return self.default_root

    def _key_for(self, skill: Skill | None) -> tuple[Path, int | None]:
        root = self._root_for(skill)
        found = skill is not None and (self.data_root / skill.dataset).is_dir()
        return root, (skill.mock_episode if found else None)

    def _load_frames(self, root: Path, episode: int | None = None) -> list[bytes] | None:
        # The configured episode may not exist in a shorter dataset: fall back to the first one.
        for episode in dict.fromkeys((self.episode if episode is None else episode, self.episode, 0)):
            try:
                return load_episode_jpegs(root, episode, self.camera_key, self.stride)
            except (StopIteration, OSError, KeyError, ValueError):
                continue
        return None

    def _start_load(self, key: tuple[Path, int | None]) -> threading.Event:
        with self._lock:
            done = self._loading.get(key)
            if done is not None:
                return done
            done = self._loading[key] = threading.Event()

        def work() -> None:
            frames = self._load_frames(*key)
            with self._lock:
                self._cache[key] = frames
            done.set()

        threading.Thread(target=work, name="mock-scene-load", daemon=True).start()
        return done

    def _load(self, key: tuple[Path, int | None], wait: bool, timeout: float | None = None) -> list[bytes] | None:
        done = self._start_load(key)
        if wait and not done.wait(timeout):
            return None
        with self._lock:
            return self._cache.get(key)

    def latest(self) -> tuple[bytes | None, float, str]:
        with self._lock:
            return self._frames[self._index], time.time(), "rollout" if self._playing else "camera"

    def grab(self) -> bytes:
        jpeg, _, _ = self.latest()
        assert jpeg is not None
        self.last_path = save_jpeg(jpeg, self.frames_dir)
        return jpeg

    def _on_event(self, e: Event) -> None:
        if e.kind == "step_starting":
            # Show the first frame of the recording this skill replays, so a check that compares
            # before and after sees one recording, not the end of another one.
            skill = self.skills.get(e.data.get("skill", ""))
            frames = self._load(self._key_for(skill), wait=True, timeout=5.0)
            if frames:
                with self._lock:
                    self._play_token += 1
                    self._frames, self._index, self._playing = frames, 0, False
        elif e.kind == "step_started":
            skill = self.skills.get(e.data.get("skill", ""))
            play_s = (skill.duration_s if skill else 20.0) / self.mock_speed
            with self._lock:
                self._play_token += 1
                token = self._play_token
                self._idle_since = None
            key = self._key_for(skill)
            self._start_load(key)
            threading.Thread(target=self._play, args=(token, key, play_s), daemon=True).start()
        elif e.kind in ("plan_done", "plan_stopped"):
            with self._lock:
                self._idle_since = time.monotonic()
        elif e.kind == "plan_started":
            with self._lock:
                self._idle_since = None

    def _play(self, token: int, key: tuple[Path, int | None], play_s: float) -> None:
        started = time.monotonic()
        frames = self._load(key, wait=True, timeout=max(play_s, 1.0)) or self._cache.get(self._default_key) or self._frames
        n = len(frames)
        # Finish slightly before the mock runner returns, so the check sees the last frame.
        remaining = max(play_s * 0.95 - (time.monotonic() - started), 0.1)
        step = remaining / n
        with self._lock:
            if token != self._play_token:
                return
            self._frames, self._index, self._playing = frames, 0, True
        for i in range(n):
            with self._lock:
                if token != self._play_token:
                    return
                self._index = i
            time.sleep(step)
        with self._lock:
            if token == self._play_token:
                self._index = n - 1
                self._playing = False

    def _reset_watch(self) -> None:
        while True:
            time.sleep(0.5)
            with self._lock:
                if self._idle_since is not None and time.monotonic() - self._idle_since > self.reset_after_s:
                    self._frames = self._cache.get(self._default_key) or self._frames
                    self._index = 0
                    self._playing = False
                    self._idle_since = None
