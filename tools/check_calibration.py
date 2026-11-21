"""Sanity-check LeRobot calibration files (FAQ step 3).

Every joint needs range_min < range_max with a wide gap; wrist_roll is always 0-4095.
A gap of a few hundred ticks means the joint wasn't moved through its full travel.

Usage: uv run python tools/check_calibration.py [--min-gap 1000]
"""

import argparse
import json
import sys
from pathlib import Path

ROOT = Path.home() / ".cache/huggingface/lerobot/calibration"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--min-gap", type=int, default=1000)
    args = ap.parse_args()
    files = sorted(ROOT.rglob("*.json"))
    if not files:
        print(f"no calibration files under {ROOT}; run `just calibrate`")
        return 1
    ok = True
    for f in files:
        print(f.relative_to(ROOT))
        for joint, c in json.loads(f.read_text()).items():
            lo, hi = c.get("range_min"), c.get("range_max")
            gap = (hi - lo) if lo is not None and hi is not None else None
            flag = "ok" if gap and gap >= args.min_gap else "RECALIBRATE"
            ok &= flag == "ok"
            print(f"  {joint:15s} {lo!s:>5} .. {hi!s:<5} gap {gap!s:>5}  {flag}")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
