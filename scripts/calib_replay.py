"""Calibration check: replay a recorded episode and compare measured joints with the recording.

Usage:
  uv run python scripts/calib_replay.py <dataset_root> [--episode N] [--dry-run]

The arm is first moved slowly (3 s ramp) to the episode's first recorded action, because
lerobot-replay sends frame 0 directly and the arm would jump there at full speed.

During recording the follower tracked the leader with the same lag and load, so measured
vs recorded *state* is a fair comparison: a constant per-joint offset of several degrees
means the calibration moved since the recording. The gripper is reported but not judged:
without the object in hand it closes further than in the demo.
"""

import argparse
import os
import time
from pathlib import Path

import numpy as np
from lerobot.datasets import LeRobotDataset
from lerobot.robots import make_robot_from_config
from lerobot.robots.so_follower import SO101FollowerConfig

SKIP_S = 1.0  # first second: arm still settling from the ramp
OFFSET_WARN = 3.0  # joint units (degrees for body joints in lerobot 0.7 default mode)


def load_env(path: Path) -> None:
    if not path.exists():
        return
    for line in path.read_text().splitlines():
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            key, value = line.split("=", 1)
            os.environ.setdefault(key.strip(), value.strip().strip("'\""))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("root", type=Path)
    ap.add_argument("--episode", type=int, default=0)
    ap.add_argument("--dry-run", action="store_true", help="load the episode, do not touch the arm")
    args = ap.parse_args()

    load_env(Path(__file__).resolve().parent.parent / ".env")
    root = args.root.expanduser().resolve()
    ds = LeRobotDataset(f"local/{root.name}", root=root, episodes=[args.episode])
    names = ds.features["action"]["names"]
    cols = ds.hf_dataset.select_columns(["action", "observation.state"])
    actions = np.stack([np.asarray(r["action"]) for r in cols])
    rec_state = np.stack([np.asarray(r["observation.state"]) for r in cols])
    print(f"{root.name} ep {args.episode}: {len(actions)} frames @ {ds.fps} fps")
    if args.dry_run:
        print("first action:", dict(zip(names, actions[0].round(1))))
        return

    cfg = SO101FollowerConfig(port=os.environ["FOLLOWER_PORT"], id=os.environ.get("FOLLOWER_ID", "follower_cb"))
    robot = make_robot_from_config(cfg)
    robot.connect()
    meas = []
    try:
        obs = robot.get_observation()
        start = np.array([obs[n] for n in names])
        ramp_steps = 3 * ds.fps
        for k in range(1, ramp_steps + 1):
            target = start + (actions[0] - start) * k / ramp_steps
            robot.send_action(dict(zip(names, target)))
            time.sleep(1 / ds.fps)
        period = 1 / ds.fps
        t_next = time.perf_counter()
        for a in actions:
            obs = robot.get_observation()
            meas.append([obs[n] for n in names])
            robot.send_action(dict(zip(names, a)))
            t_next += period
            time.sleep(max(0.0, t_next - time.perf_counter()))
    finally:
        robot.disconnect()

    meas = np.asarray(meas)
    skip = int(SKIP_S * ds.fps)
    err = meas[skip:] - rec_state[skip:]
    print(f"\n{'joint':16s} {'mean(meas-rec)':>15s} {'mean|err|':>10s} {'max|err|':>9s}")
    for i, n in enumerate(names):
        flag = ""
        if n != "gripper.pos" and abs(err[:, i].mean()) > OFFSET_WARN:
            flag = "  <-- constant offset"
        print(f"{n:16s} {err[:, i].mean():15.2f} {np.abs(err[:, i]).mean():10.2f} {np.abs(err[:, i]).max():9.2f}{flag}")
    out = Path("logs") / f"calib_replay_{root.name}_ep{args.episode}_{time.strftime('%Y%m%d_%H%M%S')}.npz"
    out.parent.mkdir(exist_ok=True)
    np.savez(out, names=names, measured=meas, recorded_state=rec_state, actions=actions)
    print(f"\nsaved {out}")


if __name__ == "__main__":
    main()
