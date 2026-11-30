# Design: brain, perception and voice (team claudeo_bisio)

What we built at Mosaico Physical Education Vol. 1 and why. Decisions with alternatives are
in [DECISIONS.md](../DECISIONS.md); measurements in `docs/perception.md`, `docs/mosaico.md`,
`docs/robot_runs.md`.

## One decision-maker

```
operator --speech--> ElevenLabs agent (STT -> LLM -> TTS)
                          | client tools (Python, on the laptop)
                          v
  look  run_plan  replace_next  pause  resume  stop  status  query_mosaico  list_skills
                          |
                    brain (this repo)
     perception        plan executor            Mosaico queries
     (camera ->        (runner per skill,        (demos, durations, runs,
      detector/VLM)     check, retry)             success rate, difficulty,
                                                  feasibility)
                          |
                   lerobot-rollout (ACT checkpoint per skill) -> SO-101
```

- The **ElevenLabs agent's LLM** is the only planner: it turns speech into tool calls.
- **Perception never drives the arm**; it answers questions about the static top camera.
- **Policies only execute skills** (one ACT checkpoint per skill, run with `lerobot-rollout`).
- Every backend (runner, perception, Mosaico, frames) has a mock, so voice and logic were
  built and tested before the arm and the trained policy were ready.

## Skills and plans

- `skills.yaml` is the registry: skill id, the exact training task string, checkpoint,
  duration, check question, aliases. The agent's tool schema exposes skill ids as an enum,
  so it cannot invent a task string (language-conditioned policies need it verbatim).
- The agent hands over a whole plan once (`run_plan`). The executor runs it without a
  human: run the skill, check it with the camera, retry once, move on. During a judged
  trial nobody may answer "shall I continue?", so the loop lives in code, not in the LLM.
- **Tasks** (`tasks:` in `skills.yaml`) name a plan, e.g. `cube_tower: [stack_tower, push_tower]`.
  On "do the task", `look` reports which task the table shows (`task_on_table`) and what is
  already done (`tower_built`, figurines still visible); the agent runs only the steps left, and
  names what it sees instead of guessing when the table is mixed or empty. A skill can `require`
  an earlier one: the push is skipped when stacking failed. The push check compares the frame
  from before the skill with the one after (a 1 cm move is invisible in a single frame).
- "wait" / "no, the other one" / "stop" map to `pause`, `replace_next`, `stop`. Pause and
  redirect act at skill boundaries (cutting a policy mid-grasp is unsafe and untested);
  stop acts at once. Stop is also a local key and a GUI button, not only a voice command.
- A skill ends on its duration (ACT has no done signal). On stop, `lerobot-rollout` gets
  SIGINT, returns the arm to its start pose and releases torque.

## Voice

- ElevenLabs Agents platform, agent created from code (`scripts/create_agent.py`) so the
  prompt and tools follow the registry. Push-to-talk on the laptop.
- The robot speaks unprompted: brain events ("[robot event] check_failed: ...") are pushed
  into the live conversation with `send_user_message`; the prompt tells the agent to
  narrate each in one sentence and never beyond it.
- Three roles: operator (voice drives actions), explainer (answers from Mosaico data and
  status, "I don't know" otherwise), narrator with interruption.

## Perception

- Claude (Anthropic API, `claude -p` as a fallback) answers `look` and the post-skill
  check from one top-camera frame, as JSON with a one-line reasoning shown in the GUI.
- The check is conservative: unsure means failed, which triggers the retry.
- Measured on demo frames: the top camera sees only the edge of the box, so "inside the
  box" is not visible and the check asks "is the target gone from the table" until the box
  is moved into view.

## Camera sharing

- A V4L2 camera can be streamed by one process at a time (verified), and `lerobot-rollout`
  holds both cameras while a skill runs.
- The brain's camera hub owns the top camera between skills (GUI stream and perception
  frames from one capture), releases it before each rollout, and during the rollout relays
  the frames lerobot publishes on its Foxglove WebSocket (`--display_mode=foxglove`,
  compressed JPEG). The GUI shows one continuous stream.

## Mosaico: data the robot uses

- Every demo episode is a Mosaico sequence (`claudeo_bisio_*`, nothing private in
  metadata). Every rollout is recorded too and ingested after the camera check with its
  outcome (`eval`, `skill`, `success`, `checkpoint`): Mosaico metadata cannot be edited
  after ingest, so the outcome is known before ingest.
- `query_mosaico` answers from real data only: demo count, typical duration, last run,
  success rate, **difficulty** (a transparent score from success rate, duration spread,
  demo count and retries, returned with its evidence and rule) and **feasibility**.
- **Skill durations** come from the demos: at startup each skill's rollout length is set to its
  slowest demonstration in Mosaico + 10% (ACT has no done signal, so the rollout ends on time).
  A skill without demos keeps the `skills.yaml` value.
- **Feasibility** ("the reindeer is further left than any of my demos, I may not manage"):
  the start position of the target in the first frame of each demo, read from Mosaico and
  located by a fast local detector, forms a coverage map; the current position is compared
  with it before a plan runs. The agent warns and still tries; it never asks the operator
  to move things.

## GUI

A local web page (`http://127.0.0.1:8765`) for the laptop screen (2560x1600), in the MADE
design system (tokens, Manrope, light theme by default with a dark toggle, colour only for
robot and safety state), without the MADE logo. It shows the live top camera with the
demo coverage and the current target, the plan timeline with progress, the state banner,
the conversation, the agent's tool calls and the reasoning behind each check, and Mosaico
answers as numbers and a small chart. Controls: Stop (always visible) and push-to-talk.

## Safety and rules

- No human needed during a trial; any touch, reset or restart is an intervention.
- Stop is reachable by key, by GUI and by voice.
- Sequence names start with `claudeo_bisio_`; Mosaico is shared by all teams. Never pass a
  list to a Mosaico `eq` filter: it crashed the local mosaicod.

## Known limits

Marked in the linked docs: runner startup time, return-home behaviour and the Foxglove
encoding cost in the control loop are measured on the arm on Saturday; detector accuracy
on the figurines and Claude API latency are measured once keys and frames are in place.
