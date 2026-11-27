# TODO

Deadline: Saturday 28 Nov, proof of concept on the arm: spoken "put the reindeer in the box"
-> look -> feasibility -> skill -> narration -> camera check -> answers from Mosaico, with no
human touch. Everything except the arm is tested on mocks (`just demo mock`, `docs/testing.md`).

## 1. Now (Saturday PoC)

- [ ] Move the box into the top camera's view, fix both cameras, then record per-figurine demos. [HW]
  The top camera sees only the box edge, so checks ask "gone from the table" (lenient: it passes on "hidden under the arm").
  **Done when:** a last demo frame shows the figurine inside the box and the check question is back to "inside the box".
  -> `docs/perception.md`, `skills.yaml`
- [ ] Runner A on the arm: startup time, stop returns home, Foxglove stream cost in the control loop. [HW]
  **Done when:** the checks in `docs/robot_runs.md` are filled in with measured values.
  -> `brain/runner_rollout.py`, `brain/camera_hub.py`
- [ ] Rollout outcome ingest on a real rollout dataset (validated, then injected with success). [HW]
  **Done when:** a real rollout appears in Mosaico and `success_rate` counts it.
  -> `brain/app.py` `_ingest_outcomes`, `brain/mosaico_q.py` `ingest_rollout`
- [ ] PoC run on the arm with the reindeer checkpoint (`just demo`). [HW]
  **Done when:** the full script runs end to end and `docs/robot_runs.md` records it.
- [ ] Agent polish: no "are you still there" silence prompt; no narration of tool calls.
  **Done when:** a mock voice session shows neither.
  -> `scripts/create_agent.py`, `brain/agent_prompt.md`
- [ ] Voice shutdown: Ctrl-C hangs in `PushToTalkAudio.stop` (writer join) and needs a second Ctrl-C.
  **Done when:** one Ctrl-C or `q` exits cleanly with the plan stopped.
  -> `brain/voice.py`
- [ ] GUI review fixes (MADE alignment, theme icon, typed message box).
  **Done when:** fixes from the review are in and screenshots in `docs/gui/` are refreshed.
  -> `brain/dashboard.html`, `brain/static/`

## 2. Next (Sunday)

- [ ] Runner B: warm `lerobot-rollout --interactive`, look() through `/vqa` with `--planner`. [HW]
  **Done when:** startup and /vqa latency compared with runner A in `docs/robot_runs.md`.
- [ ] Feasibility for snowman and Santa: coverage from their demos; OWLv2 fallback untuned.
  **Done when:** `just coverage` works for each skill and the overlay looks right.
- [ ] Data-collection tools (save / redo / tag) and the recording coach (coverage from Mosaico).
- [ ] Local "stop" keyword spotting as a second path besides the key and the GUI button.
- [ ] Event server: point MOSAICO_HOST at the organisers' Mosaico and re-measure query latency.
