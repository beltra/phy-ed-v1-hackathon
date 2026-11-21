"""Check a LeRobot v3.0 image dataset against the hackathon's "qualified data" rules
before ingesting it into Mosaico.

Bonus rules (Exercises page): recorded during the event window; required topics
present; no empty or corrupt sequences; a minimum duration per sequence; no
duplicates or near-identical recordings.

Checks per episode:
  - every non-auto feature is present, with no null cells
  - images decode, and the camera is not frozen (first/middle/last frames differ)
  - duration >= --min-duration seconds; timestamps strictly increasing
  - no NaN/inf in state/action; the arm actually moved (action range > --min-motion)
  - not a near-duplicate of another episode (resampled action trajectories)
  - files modified inside --window START END (ISO dates), if given

Exit code 1 if any episode fails, so it can gate `just ingest`.

Usage:
    uv run python tools/validate_dataset.py DATASET_ROOT [--min-duration 3] [--json report.json]
"""

from __future__ import annotations

import argparse
import glob
import io
import json
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from PIL import Image

AUTO = {"timestamp", "frame_index", "episode_index", "index", "task_index"}


def load(root: Path):
    info = json.loads((root / "meta/info.json").read_text())
    files = sorted(glob.glob(str(root / "data/*/*.parquet")))
    if not files:
        raise SystemExit(f"no parquet files under {root}/data")
    tables = [pq.read_table(f) for f in files]
    return info, tables, files


def decode(cell) -> np.ndarray | None:
    try:
        return np.asarray(Image.open(io.BytesIO(cell["bytes"])).convert("RGB"), dtype=np.int16)
    except Exception:
        return None


def resample(a: np.ndarray, n: int = 64) -> np.ndarray:
    idx = np.linspace(0, len(a) - 1, n)
    return np.stack([np.interp(idx, np.arange(len(a)), a[:, j]) for j in range(a.shape[1])], 1)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("root", type=Path)
    ap.add_argument("--min-duration", type=float, default=3.0, help="seconds (organisers' threshold unknown: stay well above)")
    ap.add_argument("--min-motion", type=float, default=2.0, help="min peak-to-peak of any action joint")
    ap.add_argument("--dup-threshold", type=float, default=0.08, help="normalised trajectory distance below which two episodes are near-duplicates (distinct real demos measured >=0.21; a replay with 0.5deg jitter ~0.03)")
    ap.add_argument("--window", nargs=2, metavar=("START", "END"), help="ISO datetimes, e.g. 2026-11-27T18:30 2026-11-29T16:00")
    ap.add_argument("--json", type=Path, help="write the report here")
    args = ap.parse_args()

    info, tables, files = load(args.root)
    feats = {k: v for k, v in info["features"].items() if k not in AUTO}
    img_keys = [k for k, v in feats.items() if v["dtype"] == "image"]
    vid_keys = [k for k, v in feats.items() if v["dtype"] == "video"]
    num_keys = [k for k, v in feats.items() if v["dtype"] in ("float32", "float64")]
    fps = info["fps"]

    problems: dict[int, list[str]] = {}
    global_issues = []
    if vid_keys:
        global_issues.append(f"video features {vid_keys}: Mosaico skips them; record with --dataset.video=false")
    if args.window:
        lo, hi = (datetime.fromisoformat(x).timestamp() for x in args.window)
        for f in files:
            m = Path(f).stat().st_mtime
            if not lo <= m <= hi:
                global_issues.append(f"{f} modified {datetime.fromtimestamp(m)} outside the event window")

    episodes: dict[int, dict] = {}
    for t in tables:
        cols = t.column_names
        missing = [k for k in feats if k not in cols]
        if missing:
            global_issues.append(f"missing features {missing}")
        ep_col = t.column("episode_index").to_numpy()
        for ep in np.unique(ep_col):
            sel = t.filter(t.column("episode_index") == ep)
            e = episodes.setdefault(int(ep), {"rows": [], "n": 0})
            e["rows"].append(sel)
            e["n"] += sel.num_rows

    trajs: dict[int, np.ndarray] = {}
    for ep, e in sorted(episodes.items()):
        p = problems.setdefault(ep, [])
        t = pa.concat_tables(e["rows"])
        ts = t.column("timestamp").to_numpy()
        dur = (ts[-1] - ts[0]) + 1 / fps if len(ts) else 0
        if dur < args.min_duration:
            p.append(f"duration {dur:.1f}s < {args.min_duration}s")
        if len(ts) > 1 and not np.all(np.diff(ts) > 0):
            p.append("timestamps not strictly increasing")
        for k in feats:
            if k in t.column_names and t.column(k).null_count:
                p.append(f"{k}: {t.column(k).null_count} null cells")
        for k in num_keys:
            if k not in t.column_names:
                continue
            a = np.asarray(t.column(k).to_pylist(), dtype=np.float64)
            if not np.isfinite(a).all():
                p.append(f"{k}: NaN/inf values")
            if k == "action" and a.size:
                if np.ptp(a, axis=0).max() < args.min_motion:
                    p.append(f"action barely moves (max range {np.ptp(a, axis=0).max():.2f})")
                trajs[ep] = resample(a)
        for k in img_keys:
            if k not in t.column_names or t.num_rows == 0:
                continue
            col = t.column(k)
            picks = [col[i].as_py() for i in (0, t.num_rows // 2, t.num_rows - 1)]
            imgs = [decode(c) for c in picks]
            if any(i is None for i in imgs):
                p.append(f"{k}: undecodable image")
            elif max(np.abs(imgs[0] - imgs[2]).mean(), np.abs(imgs[0] - imgs[1]).mean()) < 1.0:
                p.append(f"{k}: camera looks frozen (first/mid/last frames identical)")

    # near-duplicates: distance between resampled action trajectories, normalised by joint scale
    if trajs:
        scale = np.concatenate(list(trajs.values())).std(0) + 1e-6
        eps = sorted(trajs)
        for i, a in enumerate(eps):
            for b in eps[i + 1 :]:
                d = np.abs((trajs[a] - trajs[b]) / scale).mean()
                if d < args.dup_threshold:
                    problems[b].append(f"near-duplicate of episode {a} (d={d:.3f})")

    bad = {ep: p for ep, p in problems.items() if p}
    print(f"{args.root}: {len(episodes)} episodes, fps={fps}, images={img_keys}")
    for g in global_issues:
        print(f"  DATASET: {g}")
    for ep, p in sorted(bad.items()):
        print(f"  episode {ep:4d}: " + "; ".join(p))
    ok = not bad and not global_issues
    print("OK: all episodes qualify" if ok else f"FAIL: {len(bad)} bad episodes, {len(global_issues)} dataset issues")
    if args.json:
        args.json.write_text(json.dumps({"global": global_issues, "episodes": {str(k): v for k, v in bad.items()}}, indent=2))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
