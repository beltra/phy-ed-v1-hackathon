# Robot run sheet

Everything here is UNVERIFIED on hardware unless a result field below is filled in.
Verified without hardware: the command builds, every flag is accepted by the installed
`lerobot-rollout` help (robot sub-flags with `--robot.type=so101_follower --help`), and
`tests/test_runner_rollout.py` passes against a fake executable.

## Preconditions

- `.env` has FOLLOWER_PORT, FOLLOWER_ID, WRIST_CAM, TOP_CAM (and CAM_* if not default).
- Follower calibrated, powered, clear workspace, nothing in the gripper.
- No other process holds the cameras (close any viewer, stop perception).
- Hand near the power switch. The leader arm is not needed.

## (a) Dry run: print the command

```bash
cd ~/mosaico_hackaton
uv run python - <<'PY'
import threading
from brain.registry import load_registry
from brain.runner_rollout import RolloutRunner
RolloutRunner(dry_run=True).run(load_registry()["pick_place_reindeer"], threading.Event())
PY
```

Expect one `lerobot-rollout --strategy.type=episodic ...` line with
`--duration=25 --dataset.num_episodes=1 --dataset.reset_time_s=0 --dataset.video=false`
and no `--teleop`. Check the camera indices and port against the hardware.

## (b) Run the reindeer skill once, nothing in the gripper

```bash
cd ~/mosaico_hackaton
uv run python - <<'PY'
import threading, time
from brain.registry import load_registry
from brain.runner_rollout import RolloutRunner
r = RolloutRunner(callback=lambda k, d: print(f"{time.strftime('%H:%M:%S')} {k} {d}", flush=True))
res = r.run(load_registry()["pick_place_reindeer"], threading.Event())
print(res); print(r.last_timing)
PY
```

Log: `logs/rollout_<ts>.log`. Dataset: `data/rollouts/pick_place_reindeer_<ts>/`.
`startup_s` is spawn to the log line "Rollout setup complete, starting rollout"; the first
control step is not logged by lerobot, so true first-step latency is slightly larger
(inferred, not measured).

### Stop-returns-home test

Repeat the run with a cancel: in a second terminal, `pkill -INT -f lerobot-rollout` about 8 s
after `control_running` prints (the runner's own cancel path is the same SIGINT; the pkill
exercises the lerobot handler directly). Watch the arm: it should move back to its start
pose (about 3 s), then go limp. Do not send a second SIGINT: lerobot then exits at once and
skips the return.

To test the runner's cancel path instead, set the cancel event from a timer:

```bash
uv run python - <<'PY'
import threading
from brain.registry import load_registry
from brain.runner_rollout import RolloutRunner
c = threading.Event(); threading.Timer(12, c.set).start()
r = RolloutRunner(callback=lambda k, d: print(k, d, flush=True))
print(r.run(load_registry()["pick_place_reindeer"], c)); print(r.last_timing)
PY
```

### Results (fill in)

| Field | Value |
|---|---|
| Date / operator | |
| Full run: RunResult.ok / error | |
| Full run: startup_s (spawn to control_running) | |
| Full run: control_s (target 25) | |
| Full run: wall_s | |
| Full run: arm returned home at end? (y/n, seconds) | |
| Full run: home_to_finish_s | |
| Full run: dataset_root exists, meta/info.json present? | |
| Full run: did the keyboard listener or a missing display cause any warning in the log? | |
| Cancel run: seconds from SIGINT to process exit | |
| Cancel run: arm returned to start pose before torque off? | |
| Cancel run: dataset saved (partial episode)? | |
| Camera frames OK (no tearing / timeouts in log)? | |
| Notes | |

## Camera hub: shared top-camera stream

`brain/camera_hub.py` owns the top camera between skills and, while a rollout runs,
relays the JPEG frames `lerobot-rollout` publishes on its Foxglove server. With a hub,
`RolloutRunner` adds `--display_data=true --display_mode=foxglove --display_ip=127.0.0.1
--display_port=8766 --display_compressed_images=true` (all listed in the installed
`lerobot-rollout --help`). Verified without hardware: `tests/test_camera_hub.py` runs the
relay against the foxglove-sdk 0.25.3 server publishing `CompressedImage` on
`/observation/images/top`, the same calls lerobot makes. The topic name for a camera keyed
`top` is read from `lerobot/utils/foxglove_visualization.py` (inferred, not observed on
the arm). Both checks below are UNVERIFIED.

### (c) Control-loop timing with and without the Foxglove display

lerobot's `CycleTimer` logs at INFO a per-episode line starting `Cadence summary` (effective
Hz vs the target, ticks over budget, work mean and worst) and a run summary at the end of
the loop, plus a WARNING `Control loop is running slower (... Hz) than the target FPS`
whenever a cycle's work exceeds the budget. Run the reindeer skill (b) twice, once with
`RolloutRunner()` and once with `RolloutRunner(camera_hub=hub)`, and compare:

```bash
grep -E "Cadence summary|effective cadence|over the|running slower" logs/rollout_<ts>.log
```

JPEG-encoding two cameras every tick costs CPU inside the control loop (inferred from
`_log_foxglove_image`, which encodes synchronously); if the display run misses the 30 Hz
budget more often, the stream is too expensive at this resolution.

### (d) Stream gap at handover

Start a hub, poll `hub.latest()` every 50 ms during a rollout and log `(time, source,
timestamp)`. Measure: last `camera` frame to first `rollout` frame (release + lerobot
startup + server up), and last `rollout` frame to first `camera` frame after exit. During
both gaps `latest()` keeps returning the previous frame with its old timestamp. Also check
that `resume_after_rollout()` reopens the camera on the first try (the rollout process
must have released it on exit).

| Field | Value |
|---|---|
| Cadence summary without display (Hz, over-budget ticks) | |
| Cadence summary with display (Hz, over-budget ticks) | |
| "running slower" warnings with display (count) | |
| Gap camera -> rollout (s) | |
| Gap rollout -> camera (s) | |
| Camera reopened at first attempt? | |

## Unverified on hardware

- That the log lines used as markers appear exactly as in the source, with the real logger
  formatting (checked in source only).
- Startup time, homing time and whether SIGINT during the control loop still saves the
  partial episode.
- That a one-episode episodic run with no leader and no TTY behaves (the keyboard listener
  falls back to no listener when stdin is not a TTY, per its docstring).
- That the recorded dataset passes `tools/validate_dataset.py` in `~/mosaico`.
