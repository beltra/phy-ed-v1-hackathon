# TODO

_Open items as they stood at the end of the event._

Deadline: Saturday 28 Nov, proof of concept on the arm: spoken "put the reindeer in the box"
-> look -> feasibility -> skill -> narration -> camera check -> answers from Mosaico, with no
human touch. Everything except the arm is tested on mocks (`just demo mock`, `docs/testing.md`).

## 1. Now (Saturday PoC)

- [ ] Move the box into the top camera's view, fix both cameras, then record per-figurine demos. [HW]
  The top camera sees only the box edge, so checks ask "gone from the table" (lenient: it passes on "hidden under the arm").
  **Done when:** a last demo frame shows the figurine inside the box and the check question is back to "inside the box".
  -> `docs/perception.md`, `skills.yaml`
- [ ] Runner A on the arm: one full 25 s run (ok + check), handover gaps, and whether the GUI shows rollout frames. [HW]
  Startup, stop-returns-home and Foxglove cost are measured (`docs/robot_runs.md`, 2026-11-28).
  **Done when:** the remaining blank rows in `docs/robot_runs.md` are filled.
  -> `brain/runner_rollout.py`, `brain/camera_hub.py`
- [ ] PoC run on the arm with the reindeer checkpoint (`just demo`). [HW]
  **Done when:** the full script runs end to end and `docs/robot_runs.md` records it.
- [ ] GUI: voice pill states (listening / thinking / speaking) untested with a real mic; chip placement at the extreme top/bottom edge not seen.
  **Done when:** a real voice session shows listening / thinking / speaking correctly and the leftovers in `docs/gui/review_fixes.md` are closed.
  -> `brain/static/dashboard.js`, `brain/voice.py` `VoiceStateTracker`

- [ ] Feasibility on the new table: reindeer coverage is still from last night's camera; santa and snowman coverage built from the `_t2` data (local, not yet from Mosaico).
  Detector rebuilt and measured held-out (`docs/feasibility.md`): 0 wrong detections, recall 87-100%.
  **Done when:** reindeer demos on the new table exist, all `_t2` data is ingested, and `just coverage <skill>` rebuilds each map from Mosaico.
  -> `brain/detector.py`, `scripts/build_coverage.py`

- [ ] Warm start on the arm: `--prewarm` (default on) hands each rollout to a process with lerobot already
  imported (`brain/rollout_zygote.py`); `lerobot-rollout --help` 5.5 s cold vs 1.2 s warm on the laptop. [HW]
  **Done when:** an arm run shows `runner_spawned` with `warm=True` and startup_s about 5 s shorter, with the
  control loop at its normal rate. Fallback: `--no-prewarm`.
- [ ] Early stop at home on the arm: `HomeWatch` ends a rollout once the arm is back at its start pose.
  Checked on 140 recorded demos (never fired mid-task) and in tests; not yet on the arm. [HW]
  **Done when:** an arm run logs `runner_home_reached` about 1 s after the arm is home, then the check.
  -> `brain/home_watch.py`, `brain/runner_rollout.py`, `brain/camera_hub.py`

## 1b. Cube task (tower + push 1 cm)

- [ ] Cube task on the arm. `stack_tower` uses `act_cube_tower_lr` (20k steps, not arm-tested; a 93-episode retrain is running);
  `push_tower` is unreliable on the arm (off-centre contact, pushes sideways). [HW]
  "Do the task" -> look -> stack -> push runs by voice on the mock cube table (`just demo mock --table cubes`).
  **Done when:** the cube task runs on the arm by voice and `docs/robot_runs.md` records it.
  -> `skills.yaml`, `brain/agent_prompt.md`
- [ ] Cube demos into Mosaico: `just ingest-cubes env <complete _tower_push copy>` (the full copy is on the T7 SSD and the cloud box;
  the laptop copy was removed). Until a push episode is back on the laptop, the mock cube table cannot replay a push and its push check fails.
  **Done when:** both are in the event Mosaico and the brain prints durations "from mosaico" for both skills.
- [ ] Cube coverage is from the local `claudeo_bisio_cube_tower` while it is still being recorded; rebuild when recording ends.
  **Done when:** `just coverage stack_tower` rebuilds it from Mosaico.

## 1c. Pegs task (rectangle on the pegs)

- [ ] `place_rectangle_pegs`: ACT on `claudeo_bisio_pegs_cube` training on the cloud box (`outputs/train/act_pegs_cube`, 20k steps); `checkpoint` is null in `skills.yaml`. [HW]
  look recognises the pegs table (task `pegs`, "rectangle" listed only while loose) and feasibility has a
  40-demo coverage map; both checked on first and last frames of 3 demos.
  **Done when:** a checkpoint is pulled to the laptop, set in `skills.yaml`, and an arm run is recorded in `docs/robot_runs.md`.
  -> `skills.yaml`

## 2. Next (Sunday)

- [ ] Runner B: warm `lerobot-rollout --interactive`, look() through `/vqa` with `--planner`. [HW]
  **Done when:** startup and /vqa latency compared with runner A in `docs/robot_runs.md`.
- [ ] Feasibility for snowman and Santa: coverage from their demos; OWLv2 fallback untuned.
  **Done when:** `just coverage` works for each skill and the overlay looks right.
- [ ] Data-collection tools (save / redo / tag) and the recording coach (coverage from Mosaico).
- [ ] Local "stop" keyword spotting as a second path besides the key and the GUI button.
- [ ] Event server: point MOSAICO_HOST at the organisers' Mosaico and re-measure query latency.
