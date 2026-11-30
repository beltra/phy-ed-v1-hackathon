"""
Converts a local LeRobot v3.0 image dataset to a video dataset, with LeRobot's default video encoding.

    uv run convert_to_video.py SRC DST

The encoding is lerobot's own convert_image_to_video_dataset (what `lerobot-edit-dataset --operation.type
convert_image_to_video` runs) with its default encoder. On top of it, this keeps what that function
loses, so the result matches SRC exactly apart from the pixels (see verify_dataset_equal.py):
- episode metadata: it keeps only the index columns; the tasks, stats/* and meta/episodes/* columns
  are copied back from SRC.
- data files: it writes them through pandas, which turns fixed-size lists (action, state) into
  variable-size lists; they are cast back to the types lerobot itself writes.
- stats.json: it drops the camera stats, which training normalizes images with; SRC's is copied.
SRC is only read. DST must not exist. Convert back with convert_to_images.py.

Speed: lerobot's function decodes every PNG, writes it again as a temp PNG, then re-reads it for the
encoder, all on one thread. Here the PNG bytes go from the parquet straight to a thread pool that decodes
them (PIL releases the GIL) while the encoder consumes the frames in order. The encoder settings, the
frame conversion (av.VideoFrame.from_image), the batching into video files and all metadata come from
lerobot unchanged: only _save_batch_episodes_images, encode_video_frames and the calibration encode are
replaced, and the video bitstream is the same as lerobot's.
"""

import os

os.environ.setdefault("HF_HUB_OFFLINE", "1")  # local dirs only

import argparse
import io
import shutil
import sys
import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import av
import pyarrow.parquet as pq
from PIL import Image

import lerobot.datasets.dataset_tools as dataset_tools
from lerobot.datasets import LeRobotDataset, convert_image_to_video_dataset
from lerobot.datasets.feature_utils import get_hf_features_from_features


def lerobot_schema(features):
    # The arrow schema lerobot writes data files with (shapes are tuples once lerobot loads info.json)
    return get_hf_features_from_features({k: {**v, "shape": tuple(v["shape"])} for k, v in features.items()}).arrow_schema


POOL = None  # decode threads
PLANS = {}  # imgs_dir -> (dataset, img_key, [(from_index, to_index), ...])


def png_bytes_range(dataset, img_key, start, stop):
    """Yield the PNG bytes of rows [start, stop) in dataset order, reading one data file at a time."""
    files = sorted((dataset.root / "data").glob("*/*.parquet"))
    offset = 0
    for f in files:
        n = pq.ParquetFile(f).metadata.num_rows
        if offset + n > start and offset < stop:
            col = pq.read_table(f, columns=[img_key])[img_key]
            lo, hi = max(start, offset) - offset, min(stop, offset + n) - offset
            for row in col.slice(lo, hi - lo).to_pylist():
                yield row["bytes"]
        offset += n
        if offset >= stop:
            return


def decode_to_frame(data):
    # Same conversion as lerobot's encode_video_frames: PIL RGB image -> av.VideoFrame
    with Image.open(io.BytesIO(data)) as im:
        return av.VideoFrame.from_image(im.convert("RGB"))


def encode_stream(chunks, video_path, fps, video_encoder, width, height, lookahead=96):
    """Encode PNG bytes into video_path with lerobot's encoder options, decoding ahead on POOL."""
    options = video_encoder.get_codec_options(None, as_strings=True)
    Path(video_path).parent.mkdir(parents=True, exist_ok=True)
    with av.open(str(video_path), "w", options={"movflags": "faststart"}) as output:
        stream = output.add_stream(video_encoder.vcodec, fps, options=options)
        stream.pix_fmt = video_encoder.pix_fmt
        stream.width, stream.height = width, height
        pending = deque()

        def drain(limit):
            while len(pending) > limit:
                packet = stream.encode(pending.popleft().result())
                if packet:
                    output.mux(packet)

        for chunk in chunks:
            for data in chunk:
                pending.append(POOL.submit(decode_to_frame, data))
                drain(lookahead)
        drain(0)
        packet = stream.encode()
        if packet:
            output.mux(packet)


def image_size(data):
    with Image.open(io.BytesIO(data)) as im:
        return im.size


def save_batch_episodes_images(dataset, imgs_dir, img_key, episode_indices, num_workers=4):
    # No images are written: encode_video_frames reads the frames straight from the parquet.
    # lerobot removes imgs_dir after encoding, so it must exist.
    Path(imgs_dir).mkdir(parents=True, exist_ok=True)
    ranges, durations = [], []
    for ep in episode_indices:
        a = dataset.meta.episodes["dataset_from_index"][ep]
        b = dataset.meta.episodes["dataset_to_index"][ep]
        ranges.append((a, b))
        durations.append((b - a) / dataset.fps)
    PLANS[Path(imgs_dir)] = (dataset, img_key, ranges)
    return durations


def encode_video_frames(imgs_dir, video_path, fps, video_encoder=None, encoder_threads=None, **kwargs):
    dataset, img_key, ranges = PLANS.pop(Path(imgs_dir))
    chunks = (png_bytes_range(dataset, img_key, a, b) for a, b in ranges)
    first = next(png_bytes_range(dataset, img_key, ranges[0][0], ranges[0][0] + 1))
    width, height = image_size(first)
    encode_stream(chunks, video_path, fps, video_encoder, width, height)


def estimate_frame_size_via_calibration(dataset, img_key, episode_indices, temp_dir, fps, video_encoder,
                                        num_calibration_frames=30):
    ep = episode_indices[len(episode_indices) // 2]
    a = dataset.meta.episodes["dataset_from_index"][ep]
    b = dataset.meta.episodes["dataset_to_index"][ep]
    n = min(num_calibration_frames, b - a)
    path = Path(temp_dir) / "calibration" / img_key / "calibration.mp4"
    frames = list(png_bytes_range(dataset, img_key, a, a + n))
    width, height = image_size(frames[0])
    encode_stream([frames], path, fps, video_encoder, width, height)
    size_mb = path.stat().st_size / dataset_tools.BYTES_PER_MIB
    shutil.rmtree(path.parent)
    return size_mb / n


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("src", type=Path)
    parser.add_argument("dst", type=Path)
    parser.add_argument("--workers", type=int, default=min(os.cpu_count() or 4, 16), help="PNG decode threads")
    args = parser.parse_args()
    src, dst = args.src.resolve(), args.dst.resolve()
    if dst.exists():
        sys.exit(f"{dst} exists: refusing to overwrite it.")
    start = time.perf_counter()

    global POOL
    POOL = ThreadPoolExecutor(args.workers)
    dataset_tools._save_batch_episodes_images = save_batch_episodes_images
    dataset_tools.encode_video_frames = encode_video_frames
    dataset_tools._estimate_frame_size_via_calibration = estimate_frame_size_via_calibration

    out = convert_image_to_video_dataset(LeRobotDataset(src.name, root=src), output_dir=dst, repo_id=dst.name)

    schema = lerobot_schema(out.meta.features)
    for f in sorted((dst / "data").rglob("*.parquet")):
        pq.write_table(pq.read_table(f).select(schema.names).cast(schema), f)

    new = pq.read_table(dst / "meta/episodes").to_pylist()
    videos = {e["episode_index"]: {k: v for k, v in e.items() if k.startswith("videos/")} for e in new}
    shutil.rmtree(dst / "meta/episodes")
    for f in sorted((src / "meta/episodes").rglob("*.parquet")):
        t = pq.read_table(f)
        for col in next(iter(videos.values())):
            t = t.append_column(col, [[videos[e][col] for e in t["episode_index"].to_pylist()]])
        (dst / f.relative_to(src)).parent.mkdir(parents=True, exist_ok=True)
        pq.write_table(t, dst / f.relative_to(src))

    shutil.copyfile(src / "meta/stats.json", dst / "meta/stats.json")
    print(f"{src} -> {dst}: {len(new)} episodes in {time.perf_counter() - start:.1f} s")


if __name__ == "__main__":
    main()
