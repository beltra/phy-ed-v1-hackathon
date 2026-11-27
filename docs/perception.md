# Perception measurements

Backend: `brain/perception_claude.py` (`ClaudePerception`), frames from `brain/frames.py`.
Eval: `scripts/eval_perception.py` on `~/mosaico/data/claudeo_bisio_pick_reindeer`
(episodes 0, 1, 2; first frame expected "not in box", last frame expected "in box").

## Setup and context

- Date 2026-11-27, Linux laptop, home network (link speed and RTT not measured).
- `ANTHROPIC_API_KEY` in `.env` was empty, so the `api` backend was NOT measured.
- `cli` backend: `claude -p --tools Read --allowedTools Read --no-session-persistence
  --setting-sources "" --output-format json`, the image is read through the Read tool. Latency
  includes process start, the Read tool round trip (two model turns) and a large cached system
  prefix, so it is a pessimistic proxy for the API (one turn, image inline).
- Ground truth is inferred from the task text ("Pick up the reindeer and put it in the box")
  and from viewing episode 0 first and last frame: first has the reindeer on the table, last has
  no reindeer on the table and the arm over the box. The box is red and only partly in frame
  (top edge), so the reindeer is never seen inside it.

## Results, cli backend, 6 frames per row (3 first, 3 last)

| Model | Check question | Accuracy | check latency median / max | look latency median / max |
|---|---|---|---|---|
| haiku (claude-haiku-5-5) | "Is the reindeer inside the box?" | 3/6 | 9.8 s / 11.9 s | 10.2 s / 10.6 s |
| opus (alias, resolved by the CLI) | "Is the reindeer inside the box?" | 3/6 | 7.7 s / 9.6 s | 7.4 s / 9.5 s |
| haiku | "Is the reindeer gone from the table (not visible anywhere on the table)?" | 6/6 | 12.2 s / 15.9 s (run in parallel with the opus run, so inflated) | 11.6 s / 12.0 s |

Observations (measured):
- Both models answered every first frame correctly (false) and every last frame "false" for the
  box question, each time reasoning that the reindeer is not visible and may be hidden, which is
  the conservative behaviour the prompt asks for. The 3/6 is the same failure on all last frames,
  not noise.
- `look()` correctly listed santa, snowman, reindeer on first frames and "no reindeer" on last frames.
- Haiku was not faster than opus here; CLI overhead dominates (opus 7.7 s vs haiku 9.8 s). Do not
  read this as the API ranking.

Inferred, not verified: with this camera framing the box cannot be seen filled, so the skill check
should ask "is the reindeer gone from the table" (6/6 on 6 frames), not "is it inside the box".
That passes also if the reindeer is dropped off-table or hidden by the arm, so it is weaker evidence
of success. A different camera pose that shows the whole box would allow the stricter question.

## UNKNOWN

- API backend accuracy and latency for `claude-haiku-5-5` and `claude-opus-5-5` (needs a key:
  `uv run python scripts/eval_perception.py --backend api --model claude-haiku-5-5 claude-opus-5-5`).
- `OpenCVFrameSource` on real hardware (untested; no camera was plugged in): camera index,
  whether MJPG 640x480 is accepted, and how many warm-up frames are needed.
- Event-day frames: lighting, arm occlusion and box position will differ from the recorded set.
- Sample size is 6 frames from one dataset; accuracy figures carry no statistical weight.

## API backend, 2026-11-27 (measured)

Anthropic API from the laptop on venue-like home Wi-Fi, 8 episodes (0-5, 7, 8) of
claudeo_bisio_pick_reindeer, first and last top frame each (16 frames).

| model | check question | accuracy | check median / max | look median / max |
|---|---|---|---|---|
| claude-haiku-5-5 | "Is the reindeer inside the box?" | 3/6 (eps 0-2) | 1.7 s / 7.9 s | 1.8 s / 1.9 s |
| claude-sonnet-5-5 | "Is the reindeer inside the box?" | 3/6 (eps 0-2) | 2.1 s / 2.5 s | 2.5 s / 3.1 s |
| claude-opus-5-5 | "Is the reindeer inside the box?" | 3/6 (eps 0-2) | 1.8 s / 2.6 s | 2.4 s / 2.5 s |
| claude-haiku-5-5 | "Is the reindeer gone from the table?" | 15/16 | 2.6 s / 3.5 s | 1.7 s / 1.9 s |
| claude-opus-5-5 | "Is the reindeer gone from the table?" | 16/16 | 1.9 s / 2.5 s | 2.1 s / 2.5 s |

"Inside the box" fails on every last frame for every model: the box interior is out of
view and the models (correctly) refuse to confirm. Default perception model: claude-opus-5-5.
16 frames from one session carry little statistical weight; venue lighting is untested.
