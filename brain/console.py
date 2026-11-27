"""Text console over the same tools the voice agent calls (no ElevenLabs minutes used).

  uv run python -m brain.console
  > run_plan {"steps": ["pick_place_reindeer"]}
  > status
  > stop          (or Ctrl-C: stops the plan; the arm returns home)
"""

from __future__ import annotations

import argparse
import json
import shlex

from brain.app import add_backend_args, build_brain


def main() -> None:
    ap = argparse.ArgumentParser()
    add_backend_args(ap)
    args = ap.parse_args()
    brain = build_brain(args)
    brain.bus.subscribe(lambda e: e.speak and print(f"\n  {e.text()}"))
    print(f"tools: {', '.join(brain.handlers)}   (events log: {brain.bus.log_path})")
    try:
        while True:
            try:
                line = input("> ").strip()
            except EOFError:
                break
            if not line:
                continue
            name, _, rest = line.partition(" ")
            try:
                params = json.loads(rest) if rest.strip().startswith("{") else _kv(rest)
            except (json.JSONDecodeError, ValueError) as exc:
                print(f"bad params: {exc}")
                continue
            print(json.dumps(brain.call(name, params), indent=2, default=str))
    except KeyboardInterrupt:
        print("\nstop")
    finally:
        brain.executor.stop("console exit")


def _kv(rest: str) -> dict:
    """key=value pairs; a comma in a value makes a list (steps=a,b)."""
    out: dict = {}
    for tok in shlex.split(rest):
        k, _, v = tok.partition("=")
        out[k] = v.split(",") if "," in v or k == "steps" else v
    return out


if __name__ == "__main__":
    main()
