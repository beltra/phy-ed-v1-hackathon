"""Convert a video-encoded LeRobot v3.0 dataset into an image (PNG-in-parquet) dataset.

The Mosaico LeRobot bridge skips video features, and the hackathon records with
`--dataset.video=false`. This turns any public dataset into the same format, so we
can rehearse ingestion and training on it.

Usage:
    uv run python tools/video_to_images.py SRC_ROOT DST_ROOT [--episodes 0 1 2] [--repo-id local/name]
"""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path

from lerobot.datasets.lerobot_dataset import LeRobotDataset

# Keys LeRobot adds itself on add_frame/save_episode; they must not be in the frame dict.
AUTO_KEYS = {"timestamp", "frame_index", "episode_index", "index", "task_index"}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("src", type=Path, help="root of the source dataset (contains meta/, data/, videos/)")
    ap.add_argument("dst", type=Path, help="root of the new image dataset (must not exist)")
    ap.add_argument("--episodes", type=int, nargs="*", help="subset of episode indices (default: all)")
    ap.add_argument("--repo-id", default=None, help="repo id for the new dataset (default: local/<dst name>)")
    ap.add_argument("--overwrite", action="store_true", help="delete DST first if it exists")
    args = ap.parse_args()

    if args.dst.exists():
        if not args.overwrite:
            raise SystemExit(f"{args.dst} exists; pass --overwrite to replace it")
        shutil.rmtree(args.dst)

    src = LeRobotDataset(repo_id=f"local/{args.src.name}", root=args.src, episodes=args.episodes)
    features = {}
    for name, ft in src.meta.features.items():
        if name in AUTO_KEYS:
            continue
        ft = dict(ft)
        if ft["dtype"] == "video":
            ft["dtype"] = "image"
            ft.pop("info", None)
        features[name] = ft

    dst = LeRobotDataset.create(
        repo_id=args.repo_id or f"local/{args.dst.name}",
        fps=src.meta.fps,
        features=features,
        root=args.dst,
        robot_type=src.meta.robot_type,
        use_videos=False,
        image_writer_threads=8,
    )

    image_keys = [k for k, f in features.items() if f["dtype"] == "image"]
    current_ep = None
    for i in range(len(src)):
        item = src[i]
        ep = int(item["episode_index"])
        if current_ep is not None and ep != current_ep:
            dst.save_episode()
        current_ep = ep
        frame = {"task": item["task"]}
        for k in features:
            v = item[k]
            if k in image_keys:  # CHW float [0,1] -> HWC uint8
                v = (v.permute(1, 2, 0).clamp(0, 1) * 255).to("cpu").byte().numpy()
            elif hasattr(v, "numpy"):
                v = v.numpy()
            frame[k] = v
        dst.add_frame(frame)
    if current_ep is not None:
        dst.save_episode()
    dst.finalize()
    print(f"wrote {dst.meta.total_episodes} episodes / {dst.meta.total_frames} frames to {args.dst}")


if __name__ == "__main__":
    main()
