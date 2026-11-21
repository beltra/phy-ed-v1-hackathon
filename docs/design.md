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
- **Skill granularity:** a skill is one complete motion that ends in a stable state (object put down).
  Grasp and place stay in one skill: a mid-air handoff is fragile and needs its own demos. No skill per
  position or per shape, because the camera already gives the position; per-shape skills would cost about 3 h of arm time.

### Arm-time budget

| skill | task | demos | ~episode | vary | recovery starts |
|---|---|---|---|---|---|
| `pack_toys` (fixed figurines) or `pick_place(<figurine>)` | 1 | 50, or ~40 per figurine | 20 s | figurine/box positions, distractors | knocked-over figurine, missed grasp |
| `stack_cube` | 3 | 50 (2nd and 3rd level) | 15 s | cube and tower positions | cube misaligned in gripper, crooked stack |
| `push_forward` | 3 | 30 | 8 s | tower position | off-centre start |
| `insert_shape` | 2 | 50–80, all shapes | 15 s | shape pose, rack position | shape half on its pegs |
| DAgger corrections | all | ~60 total | as the skill | where the policy fails | its own mistakes |

That's about 3 h of teleop, or about 4 h if Task 1 needs one policy per figurine.

### Recording rules

- **Vary the scene, not the motion.** ACT copies the operator. Mixed strategies (left grasp versus top grasp) can
  average into neither, so use one operator style and one grasp per object.
- Do 3–5 warm-ups, then set `episode_s` a little above the real duration. The task must be doable from the cameras alone.
- Make 10–20% of each skill's demos recovery demos, and keep real demos where you fumbled and recovered. Tag-out demos that teach
  the wrong thing rather than keeping them in training.

### DAgger and recovery

- **Why:** ACT only knows the states in its demos. A small drift (a grasp 1 cm wide) puts it in an unseen state, and
  errors compound.
- **Recovery demos** (manual): start from a bad state on purpose (misaligned grasp, knocked-over object,
  half-inserted shape, deliberate miss and re-grasp) and finish the task.
- **DAgger** (`just dagger`, i.e. `lerobot-rollout --strategy.type=dagger`): the policy drives; when it goes
  wrong, take over with the leader arm. Only the correction segments are recorded, and they're added to the dataset before retraining.
  Controls from the lerobot 0.7 config: **space** pauses or resumes, **tab** marks a correction (the handoff behaviour itself is
  unverified without an arm, so try it on Friday).
- Recovery demos cover mistakes you imagine; DAgger covers the ones the policy actually makes, so it usually
  helps more once a first policy exists. Both are training-time only: in a judged trial, any touch or takeover is an
  intervention.

### Vision checks with Claude (optional)

- The rules (EN, verified) place no restriction on external AI services. Still, ask (question 5).
- Use: between skills only (did the cube land, which figurines remain, which shape is left), never in the
  30 Hz control loop. ACT drives the arm; the model decides what happens next. That covers "perception + planning".
- Model `claude-opus-5-5` at low effort, with 1–2 static-camera frames per call. Estimated at about a cent and a few seconds per check
  (inferred, not measured; measure on Saturday morning). It needs an Anthropic API key (none on this machine yet) and venue Wi-Fi,
  which ElevenLabs needs anyway.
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
5. Are external LLM/VLM APIs (e.g. Claude for vision checks) allowed?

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
