"""Evaluate ClaudePerception on recorded frames of the reindeer demo dataset.

First frame of an episode: reindeer outside the box (expected check False).
Last frame: reindeer put in the box (expected check True; inferred from the task text).

  uv run python scripts/eval_perception.py --backend cli --model haiku --episodes 0 1 2
  uv run python scripts/eval_perception.py --backend api --model claude-haiku-5-5 claude-opus-5-5
  uv run python scripts/eval_perception.py --backend api --dataset data/claudeo_bisio_pick_santa_t2 \\
      --target santa --episodes 0 1 2 3 --look-first-only --model claude-opus-5-5

With --target the check question is the `check` string of that target's skill in skills.yaml.
"""

from __future__ import annotations

import argparse
import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from dotenv import load_dotenv  # noqa: E402

from brain.frames import DatasetFrameSource  # noqa: E402
from brain.perception_claude import ClaudePerception  # noqa: E402
from brain.registry import load_registry  # noqa: E402

DEFAULT_DATASET = Path(__file__).resolve().parent.parent / "data" / "claudeo_bisio_pick_reindeer"
CHECK_QUESTION = "Is the reindeer gone from the table?"
LOOK_QUESTION = "Which figurines are on the table and where?"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", default=str(DEFAULT_DATASET))
    parser.add_argument("--backend", choices=["api", "cli"], default="cli")
    parser.add_argument("--model", nargs="+", default=["haiku"])
    parser.add_argument("--episodes", nargs="+", type=int, default=[0, 1, 2])
    parser.add_argument("--target", choices=["santa", "snowman", "reindeer"],
                        help="build the check question from skills.yaml for this target")
    parser.add_argument("--check-question", default=None)
    parser.add_argument("--look-first-only", action="store_true",
                        help="ask the look question on first frames only (halves the look calls)")
    parser.add_argument("--camera-key", default="observation.images.top")
    args = parser.parse_args()
    load_dotenv(Path(__file__).resolve().parent.parent / ".env")
    check_question = args.check_question or CHECK_QUESTION
    if args.target and not args.check_question:
        matches = [sk.check for sk in load_registry().values() if sk.target == args.target and sk.check]
        if not matches:
            sys.exit(f"no skill with a check question for target {args.target!r} in skills.yaml")
        check_question = matches[0]
    print(f"check question: {check_question!r}")

    for model in args.model:
        check_latency: list[float] = []
        look_latency: list[float] = []
        correct = 0
        total = 0
        for episode in args.episodes:
            for which, expected in (("first", False), ("last", True)):
                source = DatasetFrameSource(args.dataset, args.camera_key, episode, which)
                perception = ClaudePerception(source, model=model, backend=args.backend)
                check = perception.check(check_question)
                do_look = which == "first" or not args.look_first_only
                look = perception.look(LOOK_QUESTION) if do_look else None
                ok = check["success"] == expected
                correct += ok
                total += 1
                check_latency.append(check["latency_s"])
                if look:
                    look_latency.append(look["latency_s"])
                print(f"[{model}/{args.backend}] ep{episode} {which}: expected={expected} got={check['success']} "
                      f"{'OK' if ok else 'WRONG'} check={check['latency_s']}s look={look['latency_s'] if look else '-'}s "
                      f"frame={check['frame_path']}")
                print(f"    check reason: {check['reason']}")
                if look:
                    print(f"    look: {look['answer']} | objects={look['visible_objects']}")
        print(f"== {model}/{args.backend}: check accuracy {correct}/{total}; "
              f"check latency median {statistics.median(check_latency):.1f}s max {max(check_latency):.1f}s; "
              f"look latency median {statistics.median(look_latency or [0]):.1f}s max {max(look_latency or [0]):.1f}s")


if __name__ == "__main__":
    main()
