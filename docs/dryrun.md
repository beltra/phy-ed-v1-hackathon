# Dry run (2026-11-21, Linux laptop, no robot)

Rehearsal of the whole pipeline on `lerobot/svla_so101_pickplace` (LeRobot v3.0, 50 episodes,
30 fps, cameras `up` + `side`, 86 MB as video). Run with `just mosaico-up && just dryrun`.

## Results (verified: ran it)

| step | result |
|---|---|
| video → PNG-in-parquet (`tools/video_to_images.py`, 5 eps) | 1197 frames, 203 MB, ~80 s on 24 cores |
| `validate_dataset.py` | image set OK; the raw video set is rejected (Mosaico skips video) |
| `mosaico inject lerobot` (5 eps, mosaicod 0.8 local) | ~4 s; 3 topics per episode: `/timeseries`, `/observation/images/{up,side}` |
| read-back via SDK (`tools/mosaico_summary.py`) | episodes, durations, sizes, task text and our metadata all come back |
| ACT, 3000 steps, batch 8, 5070 Ti (GPU shared with 3 Isaac Sim containers) | 16 min, ~3.1 step/s, 3.7 GB VRAM, loss 5.6 → ~2 by step 750 |
| `offline_eval.py` on a training episode | per-joint MAE 0.5–3.3; latency p50 2.3 ms, p99 12 ms (budget 33 ms) |
| `run-policy` / `rollout-interactive` / `dagger` recipes, fake ports | parse and load the policy, then stop at the camera-name check (see below). With matching names they get as far as opening the serial port |

## Lessons

- **Mosaico versions:** the LeRobot bridge (`mosaico inject lerobot`) exists only on SDK `main`
  (0.8.0). PyPI has 0.7.0 and ghcr has mosaicod ≤0.7.0, which SDK main can't talk to
  ("body deserialization error"). We pin the SDK by commit and build mosaicod 0.8 locally.
- **`av` conflict:** lerobot 0.7.0 needs `av<16` (it uses `av.option`), while mosaicolabs main declares
  `av>=17`. The uv override to 15.x works for image datasets.
- **lerobot 0.7 changes:** `--wandb.*` is gone (it's `--trackio.*` now), and `lerobot-record` no longer runs
  policies. `lerobot-rollout` does that (`episodic`, `base --interactive`, `dagger`).
- **Camera names are part of the policy.** Rollout refuses a camera set whose keys differ
  from the training data ("Visual feature mismatch"). Record and run with the same `cams`.
- **Timestamps are relative in Mosaico** (0 to episode length). The event-window rule has to rely on
  ingest time or metadata, so `just ingest` stamps `recorded_at`.
- **Size:** about 40 MB per 8 s episode with 2 × 640×480 cameras, so 50 × 22 s is about 5 GB per task.
- **Speed:** local ACT is about 3 step/s while sharing the GPU. 30k steps takes about 2.5–3 h, so train on the cloud box
  and keep local as backup. Stop other GPU jobs at the event.
- **torchcodec** warns that it can't load FFmpeg. That's harmless for image datasets (lerobot
  falls back to pyav).

## Not covered (needs the event)

- Real arm: ports, calibration, teleop, recording, and the rollout itself. [HW]
- Cloud box: SSH, rsync, the GPU type there, and whether the playground repo's pins match ours.
- ElevenLabs agent: needs credits or an API key.

# Event day 1 (2026-11-28, new table, real arm)

## Measured (verified: ran it)

- **Skill start-up:** `lerobot-rollout` takes about 15 s from launch to "ready": about 6 s for
  `uv run` plus imports, 1.5 s to load the policy, and 3.5 s per camera. The two cameras connect
  one after another, and `warmup_s` is a fixed wait, not a timeout. The first action comes
  0.9 s after `/start`. After that, ACT takes 4.6 ms per step (8.1 ms with temporal
  ensembling), against a 33 ms budget.
- **Training speed, ACT, batch 8:** laptop RTX 5070 Ti, about 6 step/s alone. Cloud RTX PRO 4500
  (32 GB), 8-11 step/s alone, or 5.2 step/s each when two runs share the GPU. SmolVLA at batch 32
  on the cloud: 0.37 s/step alone, 7.8 GB. Sharing the GPU with an ACT run halves both, so
  queue jobs instead of running them in parallel.
- **Data size:** a figurine pick episode is about 125 MB and a cube tower episode about 175 MB
  (2 × 640x480, images in parquet).
- **Every trained policy lands 2-3 cm off.** This held for the santa, snowman and reindeer
  picks, the cube push and the cube tower. The checks that ruled out other causes:
  - The top camera did not move between demos and tests (0 px phase-correlation shift).
  - Calibration files were unchanged since before the first recording.
  - Neither temporal ensembling nor `n_action_steps` 15-20 fixed it.
  - The gripper foam pads were not the cause (tower tests without foam were also off).

  Held-out error on 20 DAgger corrections was flat across santa checkpoints 5k-30k (12.6-13.8
  deg mean), so earlier checkpoints are no better. Inferred cause: 30-50 demos spread over
  the whole table is too little coverage for 3 cm targets.

## Lessons

- **Cloud box (AWS Deep Learning AMI):** the AMI sets `LD_LIBRARY_PATH` to its CUDA 13.2,
  whose cuDNN 9.23 breaks the venv's cuDNN 9.26 (`CUDNN_STATUS_SUBLIBRARY_LOADING_FAILED`).
  Run training with `env -u LD_LIBRARY_PATH`. The organisers' Mosaico (0.9.0 client in
  `/opt/mosaico`) is reachable only from the box; tunnel 6726 to use it from the laptop.
- **lerobot 0.7 rollout:** dataset names must start with `rollout_`, and
  `LeRobotDataset.create` refuses an existing root. `run-policy` and `dagger` therefore write
  to timestamped folders. DAgger datasets carry an extra `intervention` column; drop it with
  `lerobot-edit-dataset --operation.type remove_feature` before merging with demos.
- **Train on a subset without copying:** `lerobot-train --dataset.episodes=[...]` and
  `--dataset.exclude_episodes=[...]`. Loading reads only the parquet files present, so a
  subset can train on a box that holds only those episodes' files plus `meta/`.
- **Disk:** every dataset load writes an uncompressed copy to `~/.cache/huggingface/datasets`
  (one merge of three datasets grew it by 19 GB). An ACT checkpoint is about 590 MB with
  optimizer state, so a 30k run with `--save_freq=5000` keeps about 3.5 GB. Clear the cache
  between jobs and keep only `last` once a run is judged.
- **Interrupted rsync leaves truncated parquet files** that break loading for the whole
  dataset. Finish with an `rsync -c` pass, or compare sizes, before training.
- **exFAT SSD:** files copied by another PC showed up as 0 bytes when it was unplugged without
  ejecting. `sync` and eject before pulling it.
- **Recording:** Esc pressed at the start of a new episode crashes `lerobot-record` on an
  empty episode, after the previous one was saved. Resume with `--resume=true`. In 0.7,
  `num_episodes` then counts only the new episodes.
