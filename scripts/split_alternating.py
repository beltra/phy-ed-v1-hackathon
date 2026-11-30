"""Split an alternating recording into two datasets by episode parity.

Usage (run inside ~/mosaico, where lerobot and the data live):
  uv run python ~/mosaico_hackaton/scripts/split_alternating.py data/claudeo_bisio_cube_alt \
      --even claudeo_bisio_cube_act1 --odd claudeo_bisio_cube_act2

Episode 0, 2, 4, ... go to --even and 1, 3, 5, ... to --odd. lerobot's split_dataset writes
<out>/<repo_id>_<split name>; the results are renamed to the given names next to the source.
Optional --drop lists source episodes to leave out of both (failed demos); the parity of the
remaining episodes is still taken from their source index, so a dropped act-1 episode does not
shift every later episode into the wrong act.
"""

import argparse
import shutil
from pathlib import Path

from lerobot.datasets import LeRobotDataset
from lerobot.datasets.dataset_tools import split_dataset


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("root", type=Path)
    ap.add_argument("--even", required=True)
    ap.add_argument("--odd", required=True)
    ap.add_argument("--drop", type=int, nargs="*", default=[])
    ap.add_argument("--limit", type=int, default=None, help="only the first N episodes (for testing)")
    args = ap.parse_args()

    root = args.root.absolute()
    ds = LeRobotDataset(f"local/{root.name}", root=root)
    n = ds.meta.total_episodes if args.limit is None else min(args.limit, ds.meta.total_episodes)
    keep = [i for i in range(n) if i not in set(args.drop)]
    splits = {"even": [i for i in keep if i % 2 == 0], "odd": [i for i in keep if i % 2 == 1]}
    targets = {"even": root.parent / args.even, "odd": root.parent / args.odd}
    for t in targets.values():
        if t.exists():
            raise SystemExit(f"{t} already exists")
    tmp = root.parent / f"_split_tmp_{root.name}"
    out = split_dataset(ds, splits=splits, output_dir=tmp)
    for name, sds in out.items():
        Path(sds.root).rename(targets[name])
        print(f"{targets[name]}: {sds.meta.total_episodes} episodes, {sds.meta.total_frames} frames")
    shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    main()
