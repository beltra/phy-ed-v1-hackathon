"""Split a LeRobot dataset into named datasets from explicit source-episode lists.

  split_lists.py SRC NAME=e1,e2,... NAME=...   (or NAME=even / NAME=odd)
Outputs land next to SRC as <NAME>; existing outputs are an error.
"""
import shutil, sys
from pathlib import Path
from lerobot.datasets import LeRobotDataset
from lerobot.datasets.dataset_tools import split_dataset

root = Path(sys.argv[1]).absolute()
ds = LeRobotDataset(f"local/{root.name}", root=root)
n = ds.meta.total_episodes
splits = {}
for arg in sys.argv[2:]:
    name, spec = arg.split("=", 1)
    if spec == "even":
        eps = list(range(0, n, 2))
    elif spec == "odd":
        eps = list(range(1, n, 2))
    else:
        eps = [int(x) for x in spec.split(",")]
    splits[name] = eps
    if (root.parent / name).exists():
        raise SystemExit(f"{root.parent / name} already exists")
tmp = root.parent / f"_split_tmp_{root.name}"
shutil.rmtree(tmp, ignore_errors=True)
out = split_dataset(ds, splits=splits, output_dir=tmp)
for name, sds in out.items():
    Path(sds.root).rename(root.parent / name)
    print(f"{name}: {sds.meta.total_episodes} episodes, {sds.meta.total_frames} frames", flush=True)
shutil.rmtree(tmp, ignore_errors=True)
