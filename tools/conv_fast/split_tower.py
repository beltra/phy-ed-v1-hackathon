"""
Split each cube-tower demo into two LeRobot v3.0 image datasets at the release of the first cube.

    uv run python split_tower.py SRC DST_PHASE1 DST_PHASE2

Phase 1: start .. release of cube 1 + TAIL frames (grasp the right cube, place it on the centre cube).
Phase 2: release of cube 1 .. end (grasp the left cube, place it on the tower, return home).
Rows are copied with their image bytes untouched; frame_index, timestamp, index and episode_index
are renumbered. Numeric stats are recomputed with lerobot; image stats are kept from SRC.
Episodes whose gripper trace does not show grasp -> release -> grasp are skipped.
"""

import json
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

TAIL = 15  # frames kept after the release so phase 1 ends with the gripper lifted off the tower
TASKS = ("Place the right cube on the centre cube", "Place the left cube on the tower")


def cut_point(grip: np.ndarray) -> int | None:
    thr = grip.max() * 0.45
    closes = [i for i in range(1, len(grip)) if grip[i] < thr <= grip[i - 1]]
    opens = [i for i in range(1, len(grip)) if grip[i] >= thr > grip[i - 1]]
    if len(closes) < 2:
        return None
    rel = [o for o in opens if closes[0] < o < closes[1]]
    return rel[0] if rel else None


def main():
    src, d1, d2 = (Path(a).resolve() for a in sys.argv[1:4])
    for d in (d1, d2):
        if d.exists():
            sys.exit(f"{d} exists")
    info = json.loads((src / "meta/info.json").read_text())
    fps = info["fps"]
    schema = pq.read_schema(sorted((src / "data").rglob("*.parquet"))[0])
    src_eps = pq.read_table(src / "meta/episodes").to_pandas()
    stats_cols = [c for c in src_eps.columns if c.startswith("stats/")]
    out = {d1: {"rows": 0, "eps": [], "file": 0}, d2: {"rows": 0, "eps": [], "file": 0}}
    skipped = []
    for f in sorted((src / "data").rglob("*.parquet")):
        t = pq.read_table(f)
        epi = np.asarray(t["episode_index"])
        for ep in dict.fromkeys(epi.tolist()):
            rows = np.flatnonzero(epi == ep)
            et = t.take(pa.array(rows))
            grip = np.stack(et["observation.state"].to_numpy(zero_copy_only=False))[:, 5]
            c = cut_point(grip)
            if c is None or c < 30 or len(rows) - c < 60:
                skipped.append(ep)
                continue
            for d, part in ((d1, et.slice(0, min(c + TAIL, len(rows)))), (d2, et.slice(c))):
                o = out[d]
                n, new_ep = part.num_rows, len(o["eps"])
                df = part.drop(["frame_index", "timestamp", "index", "episode_index", "task_index"])
                cols = {
                    "frame_index": pa.array(np.arange(n), pa.int64()),
                    "timestamp": pa.array(np.arange(n) / fps, pa.float32()),
                    "index": pa.array(np.arange(o["rows"], o["rows"] + n), pa.int64()),
                    "episode_index": pa.array(np.full(n, new_ep), pa.int64()),
                    "task_index": pa.array(np.zeros(n), pa.int64()),
                }
                for k, v in cols.items():
                    df = df.append_column(k, v)
                df = df.select(schema.names).cast(schema)
                p = d / f"data/chunk-000/file-{o['file']:03d}.parquet"
                p.parent.mkdir(parents=True, exist_ok=True)
                pq.write_table(df, p)
                row = {"episode_index": new_ep, "tasks": [TASKS[0 if d == d1 else 1]], "length": n,
                       "data/chunk_index": 0, "data/file_index": o["file"],
                       "dataset_from_index": o["rows"], "dataset_to_index": o["rows"] + n,
                       "meta/episodes/chunk_index": 0, "meta/episodes/file_index": 0, "src_episode": int(ep)}
                srow = src_eps[src_eps["episode_index"] == ep].iloc[0]
                row |= {c: srow[c] for c in stats_cols}
                o["eps"].append(row)
                o["rows"] += n
                o["file"] += 1
    for d, task in ((d1, TASKS[0]), (d2, TASKS[1])):
        o = out[d]
        (d / "meta/episodes/chunk-000").mkdir(parents=True)
        e = pd.DataFrame(o["eps"])
        (d / "src_episodes.json").write_text(json.dumps(e["src_episode"].tolist()))
        e = e.drop(columns=["src_episode"])
        pq.write_table(pa.Table.from_pandas(e, preserve_index=False), d / "meta/episodes/chunk-000/file-000.parquet")
        tasks = pd.DataFrame({"task_index": [0]}, index=pd.Index([task], name="task"))
        tasks.to_parquet(d / "meta/tasks.parquet")
        shutil.copyfile(src / "meta/stats.json", d / "meta/stats.json")
        i2 = dict(info, total_episodes=len(o["eps"]), total_frames=o["rows"], total_tasks=1,
                  splits={"train": f"0:{len(o['eps'])}"})
        (d / "meta/info.json").write_text(json.dumps(i2, indent=4))
        print(f"{d.name}: {len(o['eps'])} episodes, {o['rows']} frames")
    print("skipped source episodes:", skipped)


if __name__ == "__main__":
    main()
