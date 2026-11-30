"""Check that the arm ports in .env exist and that a calibration file exists for each arm id.

Prints only hardware values, never the rest of .env.

    uv run python scripts/check_hardware.py
Exit code 1 when a port or calibration file is missing.
"""

from __future__ import annotations

import argparse
import os
import re
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
# lerobot 0.7 stores calibration under HF_LEROBOT_CALIBRATION, by robot / teleoperator family.
CALIBRATION_ROOT = Path(
    os.environ.get("HF_LEROBOT_CALIBRATION", Path.home() / ".cache/huggingface/lerobot/calibration")
)


def read_env(path: Path) -> dict[str, str]:
    out: dict[str, str] = {}
    for line in path.read_text().splitlines():
        m = re.match(r"^\s*([A-Z_][A-Z0-9_]*)=(.*)$", line)
        if m:
            out[m.group(1)] = m.group(2).strip().strip('"').strip("'")
    return out


def check(env: dict[str, str]) -> list[str]:
    problems = []
    for role, family in (("FOLLOWER", "robots/so_follower"), ("LEADER", "teleoperators/so_leader")):
        port = env.get(f"{role}_PORT", "")
        if not port or not Path(port).exists():
            problems.append(f"{role.lower()} arm not plugged in at {port or '(unset)'}")
        calib = CALIBRATION_ROOT / family / f"{env.get(f'{role}_ID', '')}.json"
        if not calib.exists():
            problems.append(f"no calibration {calib} (run `just calibrate`)")
    present = sorted(str(p) for p in Path("/dev/serial/by-id").glob("*")) if Path("/dev/serial/by-id").exists() else []
    if problems and present:
        problems.append("serial devices present: " + ", ".join(Path(p).name for p in present))
    return problems


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--env", type=Path, default=REPO_ROOT / ".env")
    args = ap.parse_args()

    env = read_env(args.env) if args.env.exists() else {}
    for k in ("FOLLOWER_PORT", "LEADER_PORT", "FOLLOWER_ID", "LEADER_ID", "TOP_CAM", "WRIST_CAM"):
        print(f"  {k}={env.get(k, '(unset)')}")
    problems = check(env)
    for p in problems:
        print(f"  problem: {p}")
    sys.exit(1 if problems else 0)


if __name__ == "__main__":
    main()
