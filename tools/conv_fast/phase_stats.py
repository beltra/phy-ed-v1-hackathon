"""Recompute numeric stats.json in place for the phase datasets (image stats kept from the source)."""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from lerobot.datasets.compute_stats import aggregate_stats, compute_episode_stats
from lerobot.datasets.io_utils import write_stats

for root in map(Path, sys.argv[1:]):
    feats = json.loads((root / "meta/info.json").read_text())["features"]
    skip = {"index", "episode_index", "task_index", "frame_index", "timestamp"}
    keys = [k for k, v in feats.items() if v["dtype"] not in ("image", "video", "string") and k not in skip]
    eps = []
    for f in sorted((root / "data").rglob("*.parquet")):
        df = pd.read_parquet(f, columns=keys + ["episode_index"])
        for _, g in df.groupby("episode_index"):
            eps.append(compute_episode_stats({k: np.stack(g[k].values) for k in keys}, {k: feats[k] for k in keys}))
    new = aggregate_stats(eps)
    old = json.loads((root / "meta/stats.json").read_text())
    for k in old:
        if k not in new:
            new[k] = {s: np.array(v) for s, v in old[k].items()}
    write_stats(new, root)
    print(root.name, len(eps), "eps, action mean", np.round(new["action"]["mean"], 1))
