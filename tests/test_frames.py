import cv2
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from brain.frames import DatasetFrameSource

KEY = "observation.images.top"
LENGTHS = [3, 4]


def _png(value: int) -> bytes:
    ok, buf = cv2.imencode(".png", np.full((8, 8, 3), value, np.uint8))
    assert ok
    return buf.tobytes()


@pytest.fixture
def dataset(tmp_path):
    root = tmp_path / "ds"
    (root / "data" / "chunk-000").mkdir(parents=True)
    (root / "meta" / "episodes" / "chunk-000").mkdir(parents=True)
    img_type = pa.struct([("bytes", pa.binary()), ("path", pa.string())])
    for ep, length in enumerate(LENGTHS):
        table = pa.table(
            {
                KEY: pa.array([{"bytes": _png(ep * 100 + i * 10), "path": f"f{i}.png"} for i in range(length)], img_type),
                "frame_index": pa.array(range(length), pa.int64()),
                "episode_index": pa.array([ep] * length, pa.int64()),
            }
        )
        pq.write_table(table, root / "data" / "chunk-000" / f"file-{ep:03d}.parquet")
    pq.write_table(
        pa.table(
            {
                "episode_index": [0, 1],
                "length": LENGTHS,
                "data/chunk_index": [0, 0],
                "data/file_index": [0, 1],
            }
        ),
        root / "meta" / "episodes" / "chunk-000" / "file-000.parquet",
    )
    return root


def _mean(jpeg: bytes) -> float:
    return float(cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_COLOR).mean())


def test_first_last_and_index(dataset, tmp_path):
    out = tmp_path / "frames"
    first = DatasetFrameSource(dataset, KEY, episode=1, which="first", frames_dir=out).grab()
    last_src = DatasetFrameSource(dataset, KEY, episode=1, which="last", frames_dir=out)
    last = last_src.grab()
    mid = DatasetFrameSource(dataset, KEY, episode=0, which=1, frames_dir=out).grab()
    assert first[:2] == b"\xff\xd8"
    assert abs(_mean(first) - 100) < 3
    assert abs(_mean(last) - 130) < 3
    assert abs(_mean(mid) - 10) < 3
    assert last_src.last_path.exists() and last_src.last_path.suffix == ".jpg"


def test_errors(dataset, tmp_path):
    with pytest.raises(ValueError):
        DatasetFrameSource(dataset, KEY, episode=9, frames_dir=tmp_path).grab()
    with pytest.raises(ValueError):
        DatasetFrameSource(dataset, KEY, episode=0, which=3, frames_dir=tmp_path).grab()
