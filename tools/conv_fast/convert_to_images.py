"""
Converts a local LeRobot v3.0 video dataset back to an image dataset (PNG bytes in the data parquet).

    uv run convert_to_images.py SRC DST

Frames are decoded by lerobot's own decode_video_frames with torchcodec, at each row's timestamp, as
training reads them, and stored as PNGs the way lerobot's writer stores image features: compress level 6, path
frame-<frame_index:06d>.png (compress level: see --png-level). Every other file is carried over unchanged, apart from what image mode
stores differently: the camera dtype and video.* info in info.json, video_path, and the videos/*
episode columns. Data files keep their layout, one per SRC data file.
SRC is only read. DST must not exist. The inverse of convert_to_video.py.

torchcodec is required: when it cannot load FFmpeg, lerobot silently falls back to pyav, whose RGB
conversion lands about 1 dB further from the original frames. --allow-pyav lifts the check, for testing only.

Speed: the work is split into chunks of up to 64 frames of one episode and camera, which a process pool
decodes (same decode_video_frames call and timestamps as before, so the same pixels) and PNG-encodes. Each
process has its own decoder cache. The PNG compress level only changes the file size, never the pixels:
the default is 1, lerobot's own writer default, because level 6 costs several times the CPU time.
"""

import os

os.environ.setdefault("HF_HUB_OFFLINE", "1")  # local dirs only

import argparse
import io
import json
import shutil
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from PIL import Image

from convert_to_video import lerobot_schema
from lerobot.datasets.video_utils import decode_video_frames
from lerobot.utils.import_utils import get_safe_default_video_backend


CHUNK = 64  # frames per decode call, bounds memory


def init_worker():
    import torch

    torch.set_num_threads(1)


def decode_chunk(video, query, backend, png_level):
    frames = decode_video_frames(video, query, 1e-4, backend, return_uint8=True)
    out = []
    for x in frames:
        buf = io.BytesIO()
        Image.fromarray(x.permute(1, 2, 0).numpy()).save(buf, format="PNG", compress_level=png_level)
        out.append(buf.getvalue())
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("src", type=Path)
    parser.add_argument("dst", type=Path)
    parser.add_argument("--workers", type=int, default=min(os.cpu_count() or 4, 16), help="decode processes")
    parser.add_argument("--png-level", type=int, default=1, help="PNG compress level 0-9 (pixels are unaffected)")
    parser.add_argument("--allow-pyav", action="store_true", help="decode with pyav when torchcodec is unusable (testing only)")
    args = parser.parse_args()
    src, dst = args.src.resolve(), args.dst.resolve()
    if dst.exists():
        sys.exit(f"{dst} exists: refusing to overwrite it.")
    backend = get_safe_default_video_backend()
    if backend != "torchcodec" and not args.allow_pyav:
        sys.exit("torchcodec cannot load FFmpeg here (see the warning above): refusing to decode with pyav.")
    start = time.perf_counter()

    info = json.loads((src / "meta/info.json").read_text())
    cams = [k for k, v in info["features"].items() if v["dtype"] == "video"]
    if not cams:
        sys.exit(f"{src} has no video feature.")
    for k in cams:
        ft = info["features"][k]
        ft["dtype"] = "image"
        ft["info"] = {i: v for i, v in ft["info"].items() if not i.startswith("video.") and i != "has_audio"}
    template, info["video_path"] = info["video_path"], None
    schema = lerobot_schema(info["features"])

    shutil.copytree(src / "meta", dst / "meta")
    (dst / "meta/info.json").write_text(json.dumps(info, indent=4, ensure_ascii=False))
    episodes = {}
    for f in sorted((dst / "meta/episodes").rglob("*.parquet")):
        t = pq.read_table(f)
        episodes |= {e["episode_index"]: e for e in t.to_pylist()}
        pq.write_table(t.drop([c for c in t.column_names if c.startswith("videos/")]), f)

    def submit_file(pool, f):
        t = pq.read_table(f)
        eps, ts, fis = (np.asarray(t[c]) for c in ("episode_index", "timestamp", "frame_index"))
        jobs = {cam: [] for cam in cams}  # cam -> [(rows, future)]
        for cam in cams:
            for ep in dict.fromkeys(eps.tolist()):
                e, rows = episodes[ep], np.flatnonzero(eps == ep)
                video = src / template.format(video_key=cam, chunk_index=e[f"videos/{cam}/chunk_index"],
                                              file_index=e[f"videos/{cam}/file_index"])
                query = [e[f"videos/{cam}/from_timestamp"] + x for x in ts[rows].tolist()]
                for i in range(0, len(rows), CHUNK):
                    fut = pool.submit(decode_chunk, str(video), query[i:i + CHUNK], backend, args.png_level)
                    jobs[cam].append((rows[i:i + CHUNK], fut))
        return f, t, fis, jobs

    def finish_file(f, t, fis, jobs):
        for cam in cams:
            pngs = [None] * t.num_rows
            for rows, fut in jobs[cam]:
                for r, b in zip(rows, fut.result()):
                    pngs[r] = b
            paths = [f"frame-{x:06d}.png" for x in fis.tolist()]
            t = t.append_column(cam, pa.StructArray.from_arrays(
                [pa.array(pngs, pa.binary()), pa.array(paths, pa.string())], names=["bytes", "path"]))
        out = dst / f.relative_to(src)
        out.parent.mkdir(parents=True, exist_ok=True)
        pq.write_table(t.select(schema.names).cast(schema), out)
        print(f"  {f.relative_to(src)}: {t.num_rows} rows")

    # One file is submitted ahead of the one being written, so the pool does not idle at file boundaries.
    files = sorted((src / "data").rglob("*.parquet"))
    with ProcessPoolExecutor(args.workers, initializer=init_worker) as pool:
        ahead = submit_file(pool, files[0]) if files else None
        for nxt in files[1:] + [None]:
            current, ahead = ahead, (submit_file(pool, nxt) if nxt else None)
            finish_file(*current)

    print(f"{src} -> {dst}: {len(episodes)} episodes in {time.perf_counter() - start:.1f} s")


if __name__ == "__main__":
    main()
