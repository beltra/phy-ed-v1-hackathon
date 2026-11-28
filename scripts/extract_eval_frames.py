"""Extract evaluation frames (first frame and a few mid-episode frames) from LeRobot datasets.

    uv run python scripts/extract_eval_frames.py OUT_DIR DATASET_DIR [DATASET_DIR ...]

Writes OUT_DIR/<dataset>__ep<NNN>__f<FFFFF>.jpg (JPEG quality 90, as the camera hub does).
"""

from __future__ import annotations

import sys
from pathlib import Path

import cv2
import numpy as np
import pyarrow.dataset as pa_ds

CAMERA_KEY = "observation.images.top"
MID_FRACTIONS = (0.1,)


def extract(dataset: Path, out_dir: Path) -> int:
    table = pa_ds.dataset(sorted((dataset / "data").glob("chunk-*/file-*.parquet"))).to_table(
        columns=["episode_index", "frame_index", CAMERA_KEY])
    episodes = np.array(table.column("episode_index").to_pylist())
    frames = np.array(table.column("frame_index").to_pylist())
    images = table.column(CAMERA_KEY).to_pylist()
    count = 0
    for episode in sorted(set(episodes.tolist())):
        idx = np.where(episodes == episode)[0]
        idx = idx[np.argsort(frames[idx])]
        picks = [idx[0]] + [idx[int(len(idx) * f)] for f in MID_FRACTIONS]
        for k in picks:
            bgr = cv2.imdecode(np.frombuffer(images[k]["bytes"], np.uint8), cv2.IMREAD_COLOR)
            ok, jpeg = cv2.imencode(".jpg", bgr, [cv2.IMWRITE_JPEG_QUALITY, 90])
            name = f"{dataset.name}__ep{episode:03d}__f{int(frames[k]):05d}.jpg"
            (out_dir / name).write_bytes(jpeg.tobytes())
            count += 1
    return count


if __name__ == "__main__":
    out = Path(sys.argv[1])
    out.mkdir(parents=True, exist_ok=True)
    for d in sys.argv[2:]:
        print(d, extract(Path(d), out))
