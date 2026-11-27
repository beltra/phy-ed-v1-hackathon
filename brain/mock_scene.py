"""Mock camera scene for testing without the arm: a recorded demo episode stands in for the table.

Before a skill the scene shows the episode's first top frame (object on the table). When a
skill starts it replays the episode's frames over the mock skill's duration, so the GUI shows
the arm moving, then holds the last frame (object gone) for the camera check. After a plan
ends and the brain stays idle for reset_after_s, the scene resets to the first frame.

It implements both the camera hub contract (latest()) and FrameSource (grab(), last_path).
Only the recorded episode's target is coherent: other skills replay the same motion.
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
    episodes = pq.read_table(next((root / "meta" / "episodes").glob("chunk-*/file-*.parquet")))
    row = next(r for r in episodes.to_pylist() if r["episode_index"] == episode)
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
    ) -> None:
        self.frames = load_episode_jpegs(Path(dataset_root), episode, camera_key, stride)
        self.skills = skills
        self.mock_speed = mock_speed
        self.reset_after_s = reset_after_s
        self.frames_dir = frames_dir
        self.last_path: Path | None = None
        self._lock = threading.Lock()
        self._index = 0
        self._playing = False
        self._play_token = 0
        self._idle_since: float | None = None
        bus.subscribe(self._on_event)
        threading.Thread(target=self._reset_watch, name="mock-scene-reset", daemon=True).start()

    def latest(self) -> tuple[bytes | None, float, str]:
        with self._lock:
            return self.frames[self._index], time.time(), "rollout" if self._playing else "camera"

    def grab(self) -> bytes:
        jpeg, _, _ = self.latest()
        assert jpeg is not None
        self.last_path = save_jpeg(jpeg, self.frames_dir)
        return jpeg

    def _on_event(self, e: Event) -> None:
        if e.kind == "step_started":
            skill = self.skills.get(e.data.get("skill", ""))
            play_s = (skill.duration_s if skill else 20.0) / self.mock_speed
            with self._lock:
                self._play_token += 1
                token = self._play_token
                self._idle_since = None
            threading.Thread(target=self._play, args=(token, play_s), daemon=True).start()
        elif e.kind in ("plan_done", "plan_stopped"):
            with self._lock:
                self._idle_since = time.monotonic()
        elif e.kind == "plan_started":
            with self._lock:
                self._idle_since = None

    def _play(self, token: int, play_s: float) -> None:
        n = len(self.frames)
        # Finish slightly before the mock runner returns, so the check sees the last frame.
        step = max(play_s * 0.95, 0.1) / n
        with self._lock:
            self._playing = True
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
                    self._index = 0
                    self._playing = False
                    self._idle_since = None
