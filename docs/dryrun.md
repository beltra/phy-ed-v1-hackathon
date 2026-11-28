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

## Day 1 evening: measured (verified: ran it)

- **What improved the picks:** slow, centred demos with the other figurines within 5-10 cm,
  foam on, wrist turned to the object (`*_t3`, 50 per figurine). snowman_t3 then DAgger
  (`act_pick_snowman_t3_dagger1`, 50 demos + 21 corrections) is the best policy so far: about
  2 of 3 successful in the user's rollouts. A 10k fine-tune with 10 more corrections
  (`dagger2`) was worse. `n_action_steps` 10 hovers, 25 is too slow for a 25 s episode.
- **SmolVLA follows the task string:** `smolvla_figurines` (old t2 data, no foam) went to the
  snowman in 3/3 episodes with the snowman prompt and to the reindeer/santa area in 4/4 with
  the reindeer prompt, same layout. It did not complete grasps (3-6 closes per episode).
  Inference on the laptop: 6.7 ms per step, up to 280 ms when it plans a new 50-step chunk.
- **Cube tower, one ACT for the whole stack, fails at the second step** (lr2 30k, the other
  PC's 25k on 87 episodes, 12 runs). The first grasp is right (shoulder pan +16..+23 deg,
  where the demos grasp first); then it closes on the centre cube (pan -10..+3 deg) instead of
  placing. All 93 demos grasp in the same order (+20 then -25 deg), so the order is not the
  cause. Inferred: no memory (ACT sees one frame) plus 2-3 cm error, and at the placing moment
  the top camera is covered by the arm while the held cube fills the wrist view.
  Response: a two-phase split cut at the first release (`act_cube_tower_phase1/2`) and
  Diffusion Policy on the 93 episodes (`diffusion_cube_tower`).
- **Image dataset <-> AV1 video for upload** (`tools/conv_fast/`): 17 GB -> 471 MB, encoded on
  the laptop in about 7 min, decoded on the box (`--workers 6`) in 6 min. Round trip: every
  non-image column identical, images 39-45 dB PSNR. The encoder output is byte-identical to
  lerobot's `convert_image_to_video_dataset`, which is 8-9x slower (it writes and re-reads
  every frame as a temp PNG on one thread).
- **Diffusion Policy on the box:** batch 32 at 240x320 (`--policy.resize_shape=[240,320]
  --policy.crop_ratio=0.9`): 0.38 s/step alone, 8.4 GB GPU; 1.15 step/s while sharing with one
  ACT run. The training process takes 9.7 GB RAM plus about 2 GB per dataloader worker.

## Day 1 evening: lessons

- **`--dataset.exclude_episodes` / `--dataset.episodes` on a large dataset is CPU-bound:**
  1.2 step/s on 60k frames against 6 step/s for a filtered copy made with
  `lerobot-edit-dataset --operation.type delete_episodes` (episodes are renumbered).
- **`lerobot-edit-dataset --operation.type recompute_stats` writes a full copy** of the dataset
  to `~/.cache/huggingface/lerobot/<repo>_recomputed_stats`. On a full disk compute the stats
  in place with `compute_episode_stats` + `aggregate_stats` + `write_stats`.
- **Diffusion needs `diffusers`** (`lerobot[diffusion]`, 0.38-0.40), which the lock file does not
  include; install it into the box venv and call `.venv/bin/lerobot-train` directly, because
  `uv run` re-syncs the venv to the lock file.
- **torchcodec needs system FFmpeg.** The box had none, so lerobot fell back to pyav;
  `apt install ffmpeg` fixed it. The laptop's FFmpeg 8 does not load in torchcodec either.
- **A dataset on the USB SSD trains I/O-bound:** two ACT runs reading from it went from
  2.7 step/s to 1-3 s/step once a third process read from it too. Keep training data on the
  internal disk; use the SSD for transfer and backup. `HF_DATASETS_CACHE` and `TMPDIR` can point
  at the SSD when the internal disk is full.
- **Changing Wi-Fi kills running rsyncs** (broken pipe) and can leave orphan `rsync --server`
  processes on the box. Retry in a loop with `--partial`.
- **Box RAM (30 GB) is the limit, not GPU memory:** one diffusion and one ACT run leave about
  5 GB available. Every queued job waits for MemAvailable >= 8 GB.
