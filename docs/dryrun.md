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
