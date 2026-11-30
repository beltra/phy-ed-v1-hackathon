import time

import cv2
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from brain.events import EventBus
from brain.mock_scene import MockSceneHub
from brain.registry import Skill

KEY = "observation.images.top"


def _png(value: int) -> bytes:
    ok, buf = cv2.imencode(".png", np.full((8, 8, 3), value, np.uint8))
    assert ok
    return buf.tobytes()


def _make_dataset(root, base: int, lengths=(6, 6)):
    (root / "data" / "chunk-000").mkdir(parents=True)
    (root / "meta" / "episodes" / "chunk-000").mkdir(parents=True)
    img_type = pa.struct([("bytes", pa.binary()), ("path", pa.string())])
    for ep, length in enumerate(lengths):
        table = pa.table(
            {
                KEY: pa.array([{"bytes": _png(base + ep * 20 + i * 5), "path": f"f{i}.png"} for i in range(length)], img_type),
                "frame_index": pa.array(range(length), pa.int64()),
                "episode_index": pa.array([ep] * length, pa.int64()),
            }
        )
        pq.write_table(table, root / "data" / "chunk-000" / f"file-{ep:03d}.parquet")
    pq.write_table(
        pa.table(
            {
                "episode_index": list(range(len(lengths))),
                "length": list(lengths),
                "data/chunk_index": [0] * len(lengths),
                "data/file_index": list(range(len(lengths))),
            }
        ),
        root / "meta" / "episodes" / "chunk-000" / "file-000.parquet",
    )


def _skill(name: str, dataset: str, mock_episode: int | None = None) -> Skill:
    return Skill(id=name, skill="pick_place", target=name, task="t", checkpoint=None, dataset=dataset, duration_s=1.0,
                 check="c", retries=0, mock_episode=mock_episode)


def _mean(jpeg: bytes) -> float:
    return float(cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_COLOR).mean())


def _wait(pred, timeout=5.0):
    end = time.time() + timeout
    while time.time() < end:
        if pred():
            return True
        time.sleep(0.02)
    return False


@pytest.fixture
def hub_parts(tmp_path):
    data = tmp_path / "data"
    _make_dataset(data / "default", base=10)
    _make_dataset(data / "other", base=100)
    skills = {
        "a": _skill("a", "other"),
        "b": _skill("b", "missing"),
    }
    bus = EventBus()
    hub = MockSceneHub(data / "default", bus, skills, mock_speed=10.0, episode=1, frames_dir=tmp_path / "frames")
    return hub, bus


def test_default_first_frame_before_any_skill(hub_parts):
    hub, _ = hub_parts
    jpeg, _, source = hub.latest()
    assert source == "camera"
    assert abs(_mean(jpeg) - 30) < 4  # default dataset, episode 1, frame 0


def test_skill_replays_its_own_dataset_and_holds_last_frame(hub_parts):
    hub, bus = hub_parts
    bus.publish("step_started", skill="a")
    assert _wait(lambda: hub.latest()[2] == "rollout")
    assert _wait(lambda: hub.latest()[2] == "camera")
    assert abs(_mean(hub.latest()[0]) - 145) < 4  # other dataset, episode 1, last frame (100+20+25)
    assert hub.grab()[:2] == b"\xff\xd8"
    assert hub.last_path is not None and hub.last_path.exists()


def test_missing_dataset_falls_back_to_default(hub_parts):
    hub, bus = hub_parts
    bus.publish("step_started", skill="b")
    assert _wait(lambda: hub.latest()[2] == "rollout")
    assert _wait(lambda: hub.latest()[2] == "camera")
    assert abs(_mean(hub.latest()[0]) - 55) < 4  # default dataset, episode 1, last frame (10+20+25)


def test_step_started_does_not_block_on_loading(hub_parts, monkeypatch):
    hub, bus = hub_parts
    monkeypatch.setattr(hub, "_load_frames", lambda root, episode=None: time.sleep(1.0))
    hub._cache.clear()
    hub._loading.clear()
    t0 = time.monotonic()
    bus.publish("step_started", skill="a")
    assert time.monotonic() - t0 < 0.3


def test_episode_falls_back_to_first_when_absent(tmp_path):
    data = tmp_path / "data"
    _make_dataset(data / "default", base=10)
    _make_dataset(data / "short", base=100, lengths=(4,))
    hub = MockSceneHub(data / "default", EventBus(), {"a": _skill("a", "short")}, 10.0, episode=1, frames_dir=tmp_path / "f")
    key = (data / "short", None)
    assert _wait(lambda: hub._cache.get(key) is not None)
    assert abs(_mean(hub._cache[key][-1]) - 115) < 4  # episode 0, last frame


def test_skill_mock_episode_selects_its_episode(tmp_path):
    data = tmp_path / "data"
    _make_dataset(data / "default", base=10)
    _make_dataset(data / "paired", base=100)
    hub = MockSceneHub(data / "default", EventBus(), {"a": _skill("a", "paired", mock_episode=1)}, 10.0,
                       episode=0, frames_dir=tmp_path / "f")
    key = (data / "paired", 1)
    assert _wait(lambda: hub._cache.get(key) is not None)
    assert abs(_mean(hub._cache[key][0]) - 120) < 4  # episode 1, first frame
