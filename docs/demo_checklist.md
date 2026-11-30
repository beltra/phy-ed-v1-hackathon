# Demo checklist (Sunday 29 Nov)

The models below are what the training sessions reported at about 10:35. None of the cube models has
run on the arm. Mosaico (event server) holds only `claudeo_bisio_pick_reindeer_t2` (32 demos).

| Skill | Checkpoint | Arm so far |
|---|---|---|
| `pick_place_snowman` | `act_pick_snowman_t3_dagger1` 30k, 30 s | about 2 of 3; a failure dithers at the snowman |
| `pick_place_reindeer` | `act_pick_reindeer_t3_aug` 30k | better than the DAgger runs; count unknown |
| `pick_place_santa` | `act_pick_santa_t3_aug` 30k | unknown (4 eval runs not scored) |
| `stack_cube_1` | `act_cube_act1` (last; 10k from about 11:00) | never run |
| `stack_cube_2` | `act_cube_act2` (last; 10k from about 11:00) | never run |
| `push_tower` | `act_cube_push_v2_trim_hold_ft_te` 5k, 10 s | never run; the older push failed |
| `place_rectangle_pegs` | `act_pegs_cube_te` 40k (temporal ensembling), 26 s | plain 20k: imprecise drop |

Do not use: SmolVLA, `act_pick_*_dagger2*`, `act_pick_reindeer_t3_dagger1*`, `act_pick_santa_t3_dagger1`.

## 1. GUI and ElevenLabs on the mock (no arm)

Toy table: `just demo mock`. Cube table: `just demo mock --table cubes` (a built tower, the only cube
data on the laptop). Pegs table: `just demo mock --table pegs`. A wrong mic: add `--input-device N`.

- [ ] Header shows Camera, Voice connected, Mosaico ok.
- [ ] Talk button and held Space: pill goes listening, thinking, speaking; reply time appears.
- [ ] A typed message in the text box gets a spoken answer.
- [ ] "What's on the table?" names the three figurines and the box.
- [ ] "Put the snowman in the box": look and feasibility, then one sentence per robot event, check
      passed, plan done. The GUI shows the replayed arm and the plan progress.
- [ ] "Do the task" on the toy table runs all three figurines in one plan.
- [ ] During a plan, "wait": holds after the current step. "Continue": resumes.
- [ ] During a plan, "do Santa first": changes the next step, said as taking effect at the next skill.
- [ ] Stop four ways, one per run: say "stop", the Stop button, Esc in the GUI, `s` + Enter in the
      terminal. Each ends with "Stopped".
- [ ] "How many demonstrations did the reindeer learn from?" answers 32 from Mosaico.
      The same for the snowman should be "I don't know" (not in Mosaico).
- [ ] Failure: `just demo mock --mock-fail pick_place_snowman`. A retry, then a failed step,
      narrated without guessing a cause.
- [ ] Cube table, "do the task": look reports a built tower, so only the push runs and its check
      passes (verified in the text console today).
- [ ] Pegs table, "do the task": look reports pegs and a loose rectangle, feasibility says familiar,
      the place runs and its check passes (verified in the text console today).
- [ ] Interrupt the agent while it speaks; it stops talking and listens.

## 2. On the arm (`just demo robot`)

Before voice, run each skill once alone (foam pads on, box where the demos had it).

- [ ] Early stop: a skill ends about 1 s after the arm is back at rest (event `runner_home_reached`),
      not at its full duration. If it ends mid-task, run with `--no-stop-at-home`.
- [ ] Snowman by voice, full chain: look, feasibility, rollout (about 15 s to start), check, narration.
- [ ] Reindeer, then Santa, the same way. Drop either from the demo if it fails twice.
- [ ] "Do the task" with two figurines left: the plan has only those two.
- [ ] Stop during a rollout: the arm returns home and the GUI says Stopped.
- [ ] After 11:00: `stack_cube_1` alone from the rest pose, cubes on their taped spots. Then
      `stack_cube_2` on the act1 stack. Then the push with the tower where demo 13 had it (orange
      base at about (267, 267) px in the top image).

## 3. What to demo

- Safe: the snowman by voice on the arm, with the GUI, a stop, and a Mosaico question.
- If they pass the checks above: reindeer and Santa, and "do the task" on the figurines.
- The cube task on the arm only if section 2 works by noon. Otherwise show it on the mock cube
  table: look sees the tower and the agent plans the push only.

Known gaps: look does not report a two-cube stack (the agent can only guess it from the answer text);
the mock cube table cannot replay stacking (no stacking data on the laptop); the voice pill states
have not been seen with a real mic yet.
