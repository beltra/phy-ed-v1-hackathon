# Design: policies, brain and voice (team `claudeo_bisio`)

This is a plan only. Under Art. 1/9 of the rules, the task solutions and the voice app are built at
the event. This repo holds generic tooling and this design.

## Scoring we design for (100 + bonus)

| block | pts | what wins it |
|---|---|---|
| Task 1 toy packing | 10 | 3 successful trials (6), accuracy (4), no intervention (1) |
| Task 2 shape rack | 15 | 3 × 3 pts, accuracy 4, robustness 2 |
| Task 3 cube tower + push 1 cm | 20 | stacking 3 × 3, push 3 × 2, accuracy 4, robustness 1 |
| AI & technical approach | 20 | intelligence beyond hard-coding (8), **use of the Mosaico data** (7), generalisation (5) |
| ElevenLabs voice | 20 | essential role (8), **voice drives actions / robot explains itself from Mosaico data** (7), interaction quality (5) |
| Innovation | 15 | novelty, originality, ambition (5 each) |
| Data bonus | +5/3/1 | most *qualified* data: in-window, valid streams, min duration, no near-duplicates |

Judges set each task up randomly and run it 3 times, so **generalisation over object placement is
where the task points are**.

## Strategy (proposed)

Arm time is the bottleneck: one leader/follower pair, about 22 h of build time, and about 30–40 s per
demo including reset, so about 50 demos per skill takes 30–40 min. Training runs in parallel on the cloud.
The tasks are worth 45 pts; voice, AI approach and creativity (55) come from the same brain +
voice + Mosaico system, not from more arm time.

- **Order: Task 1 → Task 3 → Task 2.** Task 1 (simple pick-place, which ACT handles well) proves
  the pipeline end to end on Saturday morning. Task 3 is the most points, stacking is forgiving and
  the 1 cm push is cheap. Task 2 (5 precise insertions) is the hardest per point, so it goes last; partial
  insertions still feed accuracy and the system story. (Inferred: we have not measured ACT on peg insertion.)
- **Skills, not monolithic tasks:** `pick_place(object)`, `stack_cube`, `push_forward`,
  `insert_shape`, chained by the brain. Short episodes mean more and cleaner demos. A camera check after each step
  plus a retry gives robustness without intervention ("beyond hard-coded"). Voice gets a real job
  ("pack the reindeer and the snowman" becomes a sequence of skill calls). A weak skill is fixed with targeted DAgger
  instead of re-recording a whole task.
- **Per skill:** about 50 demos spread over a grid of object positions (the judges randomise), plus
  about 10 recovery demos from bad starts, then 3 rollouts, then `just dagger` if it's weak. Ingest everything (demos,
  rollouts, corrections) with success/fail tags.
- **People:** A on the arm (record/rollout), B on training and eval bookkeeping, C on the
  voice brain from Saturday morning against mock skills. The arm never waits on training.
- **Timeline:** Fri: setup, calibration, mount and freeze the cameras, teleop practice. Sat AM: Task 1
  skills recorded and training, voice skeleton. Sat PM: Task 1 working on the arm, record Task 3. Sat eve:
  Task 3 working, start Task 2, first full voice loop. Sun AM: DAgger fixes, Task 2 if realistic,
  voice polish, timed rehearsal of the judging runs. Sun 16:00: freeze the code.
- **Stretch:** SmolVLA on the same data once Task 1 works (language conditioning helps "new instructions"
  and Task 1 selection; no extra arm time).

### Ask the organisers (Discord) before Friday

1. Task 1: are the "three correct figurines" fixed, or named per trial? If named per trial, we need per-object
   skills or SmolVLA; plain ACT won't do it.
2. How is "accuracy" measured for each task?
3. Which cloud GPU, and how many hours per team?
4. Can we place and fix the static camera ourselves? What is the minimum sequence duration
   for the data bonus?

## Policies: ACT per task (decided)

- One ACT policy per task (or per sub-skill: Task 3 may split into `stack` and `push`).
  ACT is LeRobot's default and is reliable with about 50 demos on SO-101.
- Inputs: wrist camera + static camera + joint state. Recording uses `--dataset.video=false`.
- Data plan per task: about 50 demos, deliberately spread over the positions the judges might use.
  Same operator style, and the task should be doable from the camera feeds alone.
- Training: cloud box first. Local 5070 Ti as backup: about 3.4 steps/s at batch 8 measured in the dry run
  (while sharing the GPU), so 30k steps takes about 2.5 h. That is too slow for everything, so local is the fallback.
- Stretch: SmolVLA, one language-conditioned model, if the cloud has the GPU for it
  (`uv sync --extra smolvla`).

## Brain (built at the event)

A thin orchestrator on the laptop. It owns the robot process and exposes **tools**:

| tool | does |
|---|---|
| `start_task(task, params)` | picks the right policy checkpoint, runs it (`lerobot-record --policy.path`, so every run is also recorded) |
| `stop()` | safety stop: ends the trial |
| `status()` | what's running, how long it's been |
| `save_episode` / `redo_episode` / `tag(text)` | during **data collection**: the same as the → / ← keys, plus a spoken note stored as Mosaico metadata |
| `query_mosaico(question)` | runs canned queries over our sequences (counts, durations, success tags, last run) using `tools/mosaico_summary.py` |
| `check_success(task)` | optional: before/after static-camera frames → simple vision check (e.g. "3 cubes stacked"), which makes "the robot explains itself" honest |

Intervention rules: starting a trial and talking are allowed. Touching, resets and teleop are not.
So the brain must never need a human during a trial, and `stop()` ends the trial.

## Voice: ElevenLabs Agents (decided: concept (c), stack (a))

ElevenLabs Agents platform (hosted STT, LLM and TTS, with interruption handling), using the agent's **built-in LLM**,
so there's no extra API key. Our tools are **client tools** registered in Python
(`elevenlabs.conversational_ai.conversation.ClientTools.register`), and they run on the laptop next to the robot.
Audio goes through `sounddevice` (Linux needs `libportaudio2`). Use a headset at the event.

The three roles voice plays, one per scoring line:
1. **Operator** (drives actions): "pack the reindeer, the snowman and the tree" calls `start_task("toys", …)`.
   For Task 1, the requested figurines could come from speech, if the policy or the brain supports choosing them.
2. **Explainer** (robot and data): "how did the last tower go?" or "how many demos do you have?" calls
   `query_mosaico`, and the agent answers from real data.
3. **Data-collection assistant** (data quality): while recording, "save", "redo" or "that one was bad, the cube slipped"
   saves, re-records or tags the episode. Tags go into Mosaico metadata and are later used to filter training
   data. That is a concrete "use of the collected data" story for the 7 AI points.

Open items for the event (need credits or an API key): agent latency in a noisy room, whether client tools
can run while the policy process holds the arm, and push-to-talk versus always-on.

## Mosaico usage story (7 AI points + data bonus)

- Every recorded and eval episode is ingested with metadata: `team, dataset, task, recorded_at, recorder,
  operator, setup/positions, success, tags`.
- Use Mosaico to **pick training data** (drop episodes tagged bad or failed), to **evaluate** (success rate
  per checkpoint from eval episodes) and to **explain** (voice queries).
- `tools/validate_dataset.py` runs before every ingest, so everything we push qualifies for the bonus.

## Team split (suggested)

- **A (station):** cameras, calibration, recording, running policies.
- **B (learning):** cloud training, checkpoints, eval bookkeeping in Mosaico.
- **C (voice/brain):** ElevenLabs agent, tools, Mosaico queries, demo script.
