"""Evaluate figurine detectors on the labelled frames in data/detector_eval.

    uv run python scripts/eval_detector.py [--group heldout|heldout_even|unseen_view|all] [--model PATH] [--owl]

Groups (frames are split by episode, never by frame):
  heldout       odd-numbered episodes of the *_t2 datasets (model trained with --split even)
  heldout_even  even-numbered episodes of the *_t2 datasets (model trained with --split odd)
  unseen_view   rollout and live frames, a camera view that is not in the *_t2 datasets
  all           every labelled frame

For every frame and target a detector returns a box or None. A detection is correct when its
centre lies inside a labelled box of that target, wrong otherwise (a detection whose centre
lies in an "ignore" box is skipped). Frames where the target is not labelled count as
negatives: any detection there is wrong. Prints precision, recall, mean centre error in
pixels and mean latency per call (JPEG decode included).
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from brain.detector import ColourBlobDetector, FIGURINE_MODEL_PATH, FigurineDetector, OwlV2Detector  # noqa: E402

EVAL_DIR = REPO_ROOT / "data" / "detector_eval"
TARGETS = ("reindeer", "santa", "snowman")


def in_box(x: float, y: float, box) -> bool:
    return box[0] <= x <= box[2] and box[1] <= y <= box[3]


def frame_group(name: str) -> str:
    if "_t2__ep" in name:
        episode = int(name.split("__ep")[1][:3])
        return "heldout" if episode % 2 == 1 else "heldout_even"
    return "unseen_view"


def evaluate(detector, labels: dict, frames: list[str], skip_unsupported: bool = False) -> dict:
    stats = {t: {"visible": 0, "correct": 0, "wrong": 0, "errors": [], "ms": []} for t in TARGETS}
    for name in frames:
        jpeg = (EVAL_DIR / "frames" / name).read_bytes()
        for target in TARGETS:
            truth = labels[name].get(target, [])
            s = stats[target]
            s["visible"] += len(truth) > 0
            start = time.perf_counter()
            found = detector.locate(jpeg, target)
            s["ms"].append((time.perf_counter() - start) * 1000)
            if found is None:
                continue
            x, y = found["x"] * 640, found["y"] * 480
            if any(in_box(x, y, b) for b in labels[name].get("ignore", [])):
                continue
            hit = next((b for b in truth if in_box(x, y, b)), None)
            if hit is None:
                s["wrong"] += 1
            else:
                s["correct"] += 1
                s["errors"].append(float(np.hypot(x - (hit[0] + hit[2]) / 2, y - (hit[1] + hit[3]) / 2)))
    return stats


def report(title: str, stats: dict) -> None:
    print(f"\n{title}")
    print(f"{'target':10s} {'visible':>7s} {'correct':>7s} {'wrong':>5s} {'precision':>9s} {'recall':>6s} {'err px':>6s} {'ms/call':>7s}")
    for target, s in stats.items():
        returned = s["correct"] + s["wrong"]
        precision = f"{100 * s['correct'] / returned:.0f}%" if returned else "n/a"
        recall = f"{100 * s['correct'] / s['visible']:.0f}%" if s["visible"] else "n/a"
        err = f"{np.mean(s['errors']):.1f}" if s["errors"] else "n/a"
        print(f"{target:10s} {s['visible']:7d} {s['correct']:7d} {s['wrong']:5d} {precision:>9s} {recall:>6s} {err:>6s} {np.mean(s['ms']):7.1f}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--group", choices=["heldout", "heldout_even", "unseen_view", "all"], default="heldout")
    parser.add_argument("--only", help="comma-separated name fragments; keep only frames matching one of them (overrides --group)")
    parser.add_argument("--model", type=Path, default=FIGURINE_MODEL_PATH)
    parser.add_argument("--min-confidence", type=float, default=0.6)
    parser.add_argument("--owl", action="store_true", help="also run OWLv2 (CPU, seconds per call)")
    args = parser.parse_args()
    labels = json.loads((EVAL_DIR / "labels.json").read_text())
    if args.only:
        parts = args.only.split(",")
        frames = sorted(n for n in labels if any(p in n for p in parts))
    else:
        frames = sorted(n for n in labels if args.group == "all" or frame_group(n) == args.group)
    print(f"{len(frames)} frames in group {args.only or args.group}")
    report("old ColourBlobDetector (reindeer profile only)", evaluate(ColourBlobDetector(), labels, frames))
    report(f"FigurineDetector {args.model.name}", evaluate(FigurineDetector(args.model, args.min_confidence), labels, frames))
    if args.owl:
        report("OWLv2 (CPU)", evaluate(OwlV2Detector(), labels, frames))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
