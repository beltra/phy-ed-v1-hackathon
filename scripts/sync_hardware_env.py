"""Copy the hardware settings (arm ports and ids, cameras) from the prep repo's .env into ours.

~/mosaico/.env is where the arms are found, calibrated and recorded with (`just find-port`,
`just calibrate`, `just record`), so it is the single source for hardware. This repo's .env
keeps its own keys (API keys, agent id, Mosaico address) and gets only the hardware lines.

Then it checks that the arm ports exist and that a calibration file exists for each id.
Prints only hardware values, never the rest of either file.

    uv run python scripts/sync_hardware_env.py [--source ~/mosaico/.env] [--check-only]
Exit code 1 when a port or calibration file is missing.
"""

from __future__ import annotations

import argparse
import os
import re
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
HARDWARE_KEYS = [
    "FOLLOWER_PORT", "LEADER_PORT", "FOLLOWER_ID", "LEADER_ID",
    "WRIST_CAM", "TOP_CAM", "CAM_W", "CAM_H", "CAM_FPS", "CAM_FOURCC",
]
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


def write_keys(path: Path, values: dict[str, str]) -> list[str]:
    """Set each KEY=value line in place (append if missing); return the keys that changed."""
    text = path.read_text() if path.exists() else ""
    current = read_env(path) if path.exists() else {}
    changed = []
    for key, value in values.items():
        if current.get(key) == value:
            continue
        line = f"{key}={value}"
        if re.search(rf"^{key}=.*$", text, flags=re.M):
            text = re.sub(rf"^{key}=.*$", line, text, flags=re.M)
        else:
            text += ("" if text.endswith("\n") or not text else "\n") + line + "\n"
        changed.append(key)
    if changed:
        path.write_text(text)
        path.chmod(0o600)
    return changed


def check(env: dict[str, str]) -> list[str]:
    problems = []
    for role, family in (("FOLLOWER", "robots/so_follower"), ("LEADER", "teleoperators/so_leader")):
        port = env.get(f"{role}_PORT", "")
        if not port or not Path(port).exists():
            problems.append(f"{role.lower()} arm not plugged in at {port or '(unset)'}")
        calib = CALIBRATION_ROOT / family / f"{env.get(f'{role}_ID', '')}.json"
        if not calib.exists():
            problems.append(f"no calibration {calib} (run `just calibrate` in ~/mosaico)")
    present = sorted(str(p) for p in Path("/dev/serial/by-id").glob("*")) if Path("/dev/serial/by-id").exists() else []
    if problems and present:
        problems.append("serial devices present: " + ", ".join(Path(p).name for p in present))
    return problems


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", type=Path, default=Path.home() / "mosaico" / ".env")
    ap.add_argument("--target", type=Path, default=REPO_ROOT / ".env")
    ap.add_argument("--check-only", action="store_true")
    args = ap.parse_args()

    if not args.check_only:
        if not args.source.exists():
            sys.exit(f"hardware: {args.source} not found")
        src = read_env(args.source)
        values = {k: src[k] for k in HARDWARE_KEYS if src.get(k)}
        changed = write_keys(args.target, values)
        print("hardware: updated " + ", ".join(changed) if changed else "hardware: already in sync")

    env = read_env(args.target)
    for k in ("FOLLOWER_PORT", "LEADER_PORT", "FOLLOWER_ID", "LEADER_ID", "TOP_CAM", "WRIST_CAM"):
        print(f"  {k}={env.get(k, '(unset)')}")
    problems = check(env)
    for p in problems:
        print(f"  problem: {p}")
    sys.exit(1 if problems else 0)


if __name__ == "__main__":
    main()
