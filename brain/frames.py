"""Frame sources for perception: a live V4L2 camera or a recorded LeRobot dataset.

grab() returns JPEG bytes and also writes them to logs/frames/<timestamp>.jpg; the
path of the most recent grab is in `last_path`.
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Protocol

import cv2
import numpy as np
import pyarrow.dataset as pa_ds
import pyarrow.parquet as pq

from brain.registry import REPO_ROOT

FRAMES_DIR = REPO_ROOT / "logs" / "frames"
JPEG_QUALITY = 90


class FrameSource(Protocol):
    last_path: Path | None

    def grab(self) -> bytes: ...


def save_jpeg(jpeg: bytes, directory: Path = FRAMES_DIR) -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    stamp = time.strftime("%Y%m%d_%H%M%S") + f"_{int((time.time() % 1) * 1000):03d}"
    path = directory / f"{stamp}.jpg"
    path.write_bytes(jpeg)
    return path


def _encode_jpeg(bgr: np.ndarray) -> bytes:
    ok, buf = cv2.imencode(".jpg", bgr, [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY])
    if not ok:
        raise RuntimeError("JPEG encoding failed")
    return buf.tobytes()


def open_capture(index: int, width: int, height: int, fourcc: str) -> cv2.VideoCapture:
    """Opens a V4L2 camera with the given format; the caller checks isOpened() and releases it."""
    cap = cv2.VideoCapture(index, cv2.CAP_V4L2)
    if cap.isOpened():
        cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*fourcc))
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
    return cap


class OpenCVFrameSource:
    """Opens the V4L2 camera per grab and releases it right after.

    A V4L2 camera can be held by one process only, and the policy runner needs it
    between checks, so the device is never kept open. UNTESTED on hardware.
    """

    def __init__(
        self,
        index: int = 0,
        width: int = 640,
        height: int = 480,
        fourcc: str = "MJPG",
        warmup_frames: int = 5,
        frames_dir: Path = FRAMES_DIR,
    ) -> None:
        self.index = index
        self.width = width
        self.height = height
        self.fourcc = fourcc
        self.warmup_frames = warmup_frames
        self.frames_dir = frames_dir
        self.last_path: Path | None = None

    def grab(self) -> bytes:
        cap = open_capture(self.index, self.width, self.height, self.fourcc)
        try:
            if not cap.isOpened():
                raise RuntimeError(f"cannot open camera index {self.index}")
            # The first frames after open are often dark or stale (auto-exposure settling).
            frame = None
            for _ in range(max(1, self.warmup_frames)):
                ok, frame = cap.read()
                if not ok:
                    frame = None
            if frame is None:
                raise RuntimeError(f"camera {self.index} returned no frame")
        finally:
            cap.release()
        jpeg = _encode_jpeg(frame)
        self.last_path = save_jpeg(jpeg, self.frames_dir)
        return jpeg


class DatasetFrameSource:
    """Reads one stored frame of a LeRobot v3 dataset recorded with video=false.

    Images live inside the data parquet files as struct<bytes, path> columns holding
    PNG bytes; they are re-encoded to JPEG. `which` is "first", "last" or a frame index
    within the episode.
    """

    def __init__(
        self,
        dataset_root: str | Path,
        camera_key: str = "observation.images.top",
        episode: int = 0,
        which: str | int = "first",
        frames_dir: Path = FRAMES_DIR,
    ) -> None:
        self.root = Path(dataset_root)
        self.camera_key = camera_key
        self.episode = episode
        self.which = which
        self.frames_dir = frames_dir
        self.last_path: Path | None = None

    def _episode_file(self) -> tuple[Path, int]:
        episodes = pq.read_table(next((self.root / "meta" / "episodes").glob("chunk-*/file-*.parquet")))
        rows = [r for r in episodes.to_pylist() if r["episode_index"] == self.episode]
        if not rows:
            raise ValueError(f"episode {self.episode} not in {self.root}")
        row = rows[0]
        data_file = self.root / "data" / f"chunk-{row['data/chunk_index']:03d}" / f"file-{row['data/file_index']:03d}.parquet"
        return data_file, int(row["length"])

    def _frame_index(self, length: int) -> int:
        if self.which == "first":
            return 0
        if self.which == "last":
            return length - 1
        index = int(self.which)
        if not 0 <= index < length:
            raise ValueError(f"frame {index} outside episode of length {length}")
        return index

    def grab(self) -> bytes:
        data_file, length = self._episode_file()
        frame_index = self._frame_index(length)
        table = pa_ds.dataset(data_file).to_table(
            columns=[self.camera_key],
            filter=(pa_ds.field("episode_index") == self.episode) & (pa_ds.field("frame_index") == frame_index),
        )
        if table.num_rows != 1:
            raise RuntimeError(f"expected 1 row for episode {self.episode} frame {frame_index}, got {table.num_rows}")
        raw = table.column(self.camera_key)[0].as_py()["bytes"]
        bgr = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)
        if bgr is None:
            raise RuntimeError("stored image could not be decoded")
        jpeg = _encode_jpeg(bgr)
        self.last_path = save_jpeg(jpeg, self.frames_dir)
        return jpeg
