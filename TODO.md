# TODO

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
- [ ] Rollout outcome ingest on a real rollout dataset (validated, then injected with success). [HW]
  **Done when:** a real rollout appears in Mosaico and `success_rate` counts it.
  -> `brain/app.py` `_ingest_outcomes`, `brain/mosaico_q.py` `ingest_rollout`
- [ ] PoC run on the arm with the reindeer checkpoint (`just demo`). [HW]
  **Done when:** the full script runs end to end and `docs/robot_runs.md` records it.
- [ ] GUI: voice pill states (listening / thinking / speaking) untested with a real mic; chip placement at the extreme top/bottom edge not seen.
  **Done when:** a real voice session shows listening / thinking / speaking correctly and the leftovers in `docs/gui/review_fixes.md` are closed.
  -> `brain/static/dashboard.js`, `brain/voice.py` `VoiceStateTracker`

- [ ] Feasibility on the new table: reindeer coverage is still from last night's camera; santa and snowman coverage built from the `_t2` data (local, not yet from Mosaico).
  Detector rebuilt and measured held-out (`docs/feasibility.md`): 0 wrong detections, recall 87-100%.
  **Done when:** reindeer demos on the new table exist, all `_t2` data is ingested, and `just coverage <skill>` rebuilds each map from Mosaico.
  -> `brain/detector.py`, `scripts/build_coverage.py`

## 2. Next (Sunday)

- [ ] Runner B: warm `lerobot-rollout --interactive`, look() through `/vqa` with `--planner`. [HW]
  **Done when:** startup and /vqa latency compared with runner A in `docs/robot_runs.md`.
- [ ] Feasibility for snowman and Santa: coverage from their demos; OWLv2 fallback untuned.
  **Done when:** `just coverage` works for each skill and the overlay looks right.
- [ ] Data-collection tools (save / redo / tag) and the recording coach (coverage from Mosaico).
- [ ] Local "stop" keyword spotting as a second path besides the key and the GUI button.
- [ ] Event server: point MOSAICO_HOST at the organisers' Mosaico and re-measure query latency.
