# Testing everything without the arm

Everything except the arm is real: the ElevenLabs agent and its LLM, Claude perception, the
local Mosaico stack, feasibility and the GUI. The arm is replaced by the mock runner, and the
camera by recorded demos (`--frames scene`): the first frame of the default dataset
(`claudeo_bisio_pick_snowman_t3`, episode 10, all three figurines visible; `--table cubes` starts from three loose cubes instead) before a skill, the
skill's own recording (its `dataset` in `skills.yaml`, when present under `~/mosaico/data`)
replayed during it, that episode's last frame after it. The scene resets 20 s after a plan ends.
Mock skills run 5x faster than real ones (`--mock-speed`).

## Prerequisites

- `ANTHROPIC_API_KEY`, `ELEVENLABS_API_KEY` and `ELEVENLABS_AGENT_ID` set in `.env`
- `just mosaico-up` (postgres + mosaicod on localhost:6726)
- A headset is better than the laptop speakers, because the agent can hear itself

## 1. Console (free, no voice minutes)

```bash
just console-mock          # GUI at http://127.0.0.1:8765
> look {"question": "What is on the table?"}
> query_mosaico query=feasibility skill=pick_place_reindeer
> run_plan steps=pick_place_reindeer
> query_mosaico query=difficulty skill=pick_place_reindeer
> status
```

## 2. Voice

```bash
just voice-mock            # GUI at http://127.0.0.1:8765
```

Keys in the terminal (each followed by Enter): an empty line toggles the mic (or use the Talk
button in the GUI), `s` stops the plan locally, `q` quits, any other text is sent to the
agent as a typed message.

Things to say, and what should happen:

| say | expect |
|---|---|
| "What do you see?" | look, then a description of Santa, the snowman and the reindeer |
| "Put the reindeer in the box." | look, feasibility ("familiar"), run_plan; the GUI replays the demo; narration of the start and the passed check |
| "How many demonstrations did you learn that from?" | 10, from Mosaico |
| "Is it hard for you?" | medium, with the evidence (67% over 3 runs, duration spread) |
| "How did the last run go?" | last eval run from Mosaico |
| "Put the snowman in the box." then "wait" | pause at the next skill boundary (the snowman has no checkpoint, but the mock runs it) |
| "Stop." | stop at once; the GUI shows Stopped |

Things to watch and write down:
- When a robot event arrives while the agent is talking, does it cut itself off, queue the
  event, or drop it?
- Does the agent ask "shall I continue?" anywhere? It must not.
- Latency from the end of your sentence to the robot's reply.
- Does it say anything that no tool returned?

## 3. Known mock limits

- Each skill replays its own recording, but consecutive skills come from different
  recordings: the table jumps between them (each skill starts from its recording's initial
  layout, not from where the previous skill left it). The mock runner does not move anything.
- A skill whose dataset is missing locally replays the default dataset, which then shows
  another figurine being picked. The reindeer only has the old `claudeo_bisio_pick_reindeer`
  recording (previous table layout). Episode 10 is used for every dataset (`--frames-episode`),
  falling back to episode 0 if absent.
- The "last run" and success-rate data are the 3 fake local eval runs (`docs/mosaico.md`).
- The check can pass on "gone from the table or hidden under the arm": unsure should mean
  failed, so tighten the prompt or move the box into view.
