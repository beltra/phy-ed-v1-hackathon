"""Build the cube-stacking VLA training set from our recordings.

Usage (inside ~/mosaico, sources under <data>):
  uv run python ~/mosaico_hackaton/scripts/build_cube_vla.py <data>

Sources (episode lists checked by eye on first/last top-camera frames):
  claudeo_bisio_cube_tower_clean  full towers, task STACK_TASK. Episode 27 ends with the cubes
                                  apart and is dropped; 90-92 (fixed blue/orange/black line layout)
                                  are held out for offline evaluation.
  claudeo_bisio_cube_alt          one placement per episode, all labelled "Place the next cube on
                                  the tower". The recording does not strictly alternate, so each
                                  episode is relabelled from its start frame: three loose cubes ->
                                  STEP1_TASK, two-cube tower -> STEP2_TASK. Episode 90 starts from
                                  a finished tower and ends with the cubes apart; dropped.

Writes, next to the sources:
  claudeo_bisio_cube_vla_ours   clean (train part) + relabelled alt
  claudeo_bisio_cube_vla_eval   the held-out clean episodes
"""

import argparse
from pathlib import Path

from lerobot.datasets import LeRobotDataset
from lerobot.datasets.dataset_tools import delete_episodes, merge_datasets, modify_tasks

STACK_TASK = "Stack the right cube then the left cube on the centre cube"
STEP1_TASK = "Place the right cube on the centre cube"
STEP2_TASK = "Place the left cube on the tower"

CLEAN_DROP = [27]
CLEAN_EVAL = [90, 91, 92]
ALT_DROP = [90]


def alt_step(ep: int) -> int:
    """Which placement a cube_alt source episode records (1 or 2)."""
    if ep <= 31:
        return 1 if ep % 2 == 0 else 2
    if ep <= 71:
        return 2 if ep % 2 == 0 else 1
    if ep <= 89:
        return 1 if ep % 2 == 0 else 2
    return 1 if ep % 2 == 1 else 2


def load(root: Path) -> LeRobotDataset:
    return LeRobotDataset(f"local/{root.name}", root=root)


def subset(src: LeRobotDataset, drop: list[int], out: Path) -> LeRobotDataset:
    if out.exists():
        return load(out)
    return delete_episodes(src, drop, output_dir=out, repo_id=f"local/{out.name}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("data", type=Path)
    args = ap.parse_args()
    d = args.data.absolute()

    train_out, eval_out = d / "claudeo_bisio_cube_clean_train", d / "claudeo_bisio_cube_vla_eval"
    if not (train_out.exists() and eval_out.exists()):
        clean = load(d / "claudeo_bisio_cube_tower_clean")
        n = clean.meta.total_episodes
        subset(clean, CLEAN_DROP + CLEAN_EVAL, train_out)
        subset(clean, [i for i in range(n) if i not in CLEAN_EVAL], eval_out)
    clean_train = load(train_out)

    alt = load(d / "claudeo_bisio_cube_alt")
    kept = [i for i in range(alt.meta.total_episodes) if i not in ALT_DROP]
    alt_out = d / "claudeo_bisio_cube_alt_steps"
    if not alt_out.exists():
        alt_steps = subset(alt, ALT_DROP, alt_out)
        # delete_episodes renumbers the kept episodes 0..k-1 in source order
        tasks = {new: STEP1_TASK if alt_step(old) == 1 else STEP2_TASK for new, old in enumerate(kept)}
        modify_tasks(alt_steps, episode_tasks=tasks)
    alt_steps = load(alt_out)
    print("alt steps:", sum(alt_step(o) == 1 for o in kept), "step1,",
          sum(alt_step(o) == 2 for o in kept), "step2")

    merged = d / "claudeo_bisio_cube_vla_ours"
    if merged.exists():
        raise SystemExit(f"{merged} already exists")
    ds = merge_datasets([clean_train, alt_steps], output_repo_id=f"local/{merged.name}", output_dir=merged)
    print(merged.name, ds.meta.total_episodes, "episodes", ds.meta.total_frames, "frames")
    print("tasks", list(ds.meta.tasks.index))


if __name__ == "__main__":
    main()
