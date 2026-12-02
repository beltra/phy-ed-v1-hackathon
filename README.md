# phy-ed-v1-hackathon: a voice-driven SO-101 arm

Team `claudeo_bisio` at the Mosaico **Physical Education Vol. 1** hackathon (Albert School Milan,
27-29 Nov 2026). The challenge: teach SO-101 arms three tasks by demonstration (packing toy
figurines into a box, a shape-on-pegs rack, cube stacking), curate the demonstrations in
[Mosaico](https://github.com/mosaico-labs/mosaico), train LeRobot policies, and let people drive the
arm by voice.

What is here:

- **Brain** (`brain/`): an ElevenLabs voice agent whose LLM is the only decision-maker. It calls
  tools that look at the table (a VLM on the static camera), check feasibility against the demo
  coverage, run a plan of skills through `lerobot-rollout`, verify each skill with the camera
  (one retry), narrate progress, and answer questions from the team's data in Mosaico.
- **Operator GUI** (`brain/static/`, `brain/dashboard.py`): live camera, plan and skill state,
  voice state, event log and Mosaico data panel, in light and dark themes.
- **Data and training tooling** (`tools/`, `justfile`): record, validate against the event's data
  rules, ingest into Mosaico, ship datasets to a cloud GPU as video, train ACT / Diffusion /
  SmolVLA, run and evaluate policies, DAgger corrections.
- **Field notes** (`docs/`): the design, the rehearsal, what worked on the arm and what did not.

| | |
|---|---|
| ![GUI running step 1 of a three-figurine plan, with the camera, coverage dots and conversation](docs/gui/readme-running.png) | ![GUI Data tab with the Mosaico stats for the reindeer skill](docs/gui/readme-data.png) |
| Running a plan: the camera with the demo start positions and the target, the plan, the conversation | The Data tab: what Mosaico knows about the skill being run |

## Models and data

Policies on Hugging Face, private (`just fetch-models` downloads the ones `skills.yaml` uses into `models/`; it needs `hf auth login` with access to them):

| skill | model |
|---|---|
| pick the reindeer / snowman / santa into the box | `beltra2002/phy-ed-v1-act-pick-reindeer`, `-act-pick-snowman`, `-act-pick-santa` |
| stack cube 1, cube 2 | `beltra2002/phy-ed-v1-act-cube-act1`, `-act-cube-act2` |
| push the built tower | `beltra2002/phy-ed-v1-act-cube-push` |
| rectangle on the pegs | `beltra2002/phy-ed-v1-act-pegs-cube` |
| cube tower, Diffusion Policy (50k steps) | `beltra2002/phy-ed-v1-diffusion-cube-tower`, see [docs/diffusion](docs/diffusion/README.md) |
| cube tower / figurines, SmolVLA (8k steps) | `beltra2002/phy-ed-v1-smolvla-cube-tower`, `-smolvla-figurines` |

The recorded demonstrations (LeRobot v3.0, about 800 episodes over 17 datasets) are listed in
[docs/datasets.md](docs/datasets.md); the Hugging Face copies are private.

## Setup

```bash
git clone https://github.com/beltra/phy-ed-v1-hackathon.git && cd phy-ed-v1-hackathon
bash scripts/bootstrap.sh      # uv, just, Python 3.12 env, .env from .env.example
just doctor                    # environment check
uv run pytest -q               # brain tests: mocks only, no hardware or network
just gui-demo                  # the GUI with a fake camera and a looping mock plan, no keys needed
```

Linux: add yourself to `dialout` (`sudo usermod -aG dialout $USER`) or run `just ports-permission`
after plugging the arms. `sounddevice` needs `apt install libportaudio2`.

Running the full demo needs the arm and keys in `.env` (`ANTHROPIC_API_KEY`, `ELEVENLABS_API_KEY`,
`ELEVENLABS_AGENT_ID`; `just agent` creates the ElevenLabs agent from `skills.yaml`):

```bash
just mosaico-up                # local Mosaico (postgres + mosaicod) on localhost:6726
just fetch-models
just demo mock                 # everything real except the arm
just demo                      # on the arm
```

## Stack (pinned, see `pyproject.toml`)

| piece | version | why |
|---|---|---|
| Python | 3.12 | lerobot 0.7 needs >= 3.12 |
| lerobot | 0.7.0 | record, teleop, train, `lerobot-rollout` |
| mosaicolabs | git `main` @59bbbde (0.8.0) | `mosaico inject lerobot` exists only on main |
| av | 15.x (uv override) | lerobot needs < 16; the SDK asks >= 17 only for video topics, which are skipped |
| mosaicod (local) | 0.8.0 built from source | `infra/compose.yml` |

SmolVLA training needs `lerobot[smolvla]==0.7.0`, which pins `transformers` below the version the
brain uses, so it ran in a separate environment on the GPU server (`scripts/event_ops/gpu_server/train_vla.sh`).

## Recipes (`just` lists them all)

| step | command |
|---|---|
| ports, cameras | `just find-port`, `just find-cameras`, then write them into `.env` |
| calibrate | `just calibrate`, `just check-calibration` |
| record | `just record toys "Put the reindeer in the box" 50 22 10` |
| validate, ingest | `just validate data/<name>`, `just ingest data/<name> <name>` |
| train | `just train data/<name> act_<name> 30000` (locally), `just push` / `just pull` (cloud box) |
| run a policy | `just run-policy <checkpoint> <task> "<sentence>"`, `just rollout-interactive ...` |
| DAgger | `just dagger <checkpoint> <task> "<sentence>"` |
| rehearsal | `just mosaico-up && just dryrun` |

## Layout

- `brain/`: voice agent tools, executor, runners, perception (Claude VLM and local detectors), GUI
- `skills.yaml`: skill registry (task string, checkpoint, duration, camera check question)
- `tools/`: dataset conversion, validation, Mosaico summary, calibration check, offline eval,
  rollout variants (`rollout_full_tower.py`, `rollout_diffusion_blended.py`), `probes/`
- `scripts/`: setup, doctor, demo, agent creation, evals, dataset builders;
  `event_ops/` keeps the one-off scripts run on the laptop, the cloud box and the GPU server
  during the event, verbatim (their paths are those machines')
- `infra/compose.yml`: local Mosaico stack
- `tests/`: pytest for the brain
- `docs/`: [design](docs/design.md), [prep design](docs/prep_design.md),
  [rehearsal](docs/prep_dryrun.md), [robot runs](docs/robot_runs.md),
  [perception](docs/perception.md), [feasibility](docs/feasibility.md),
  [datasets](docs/datasets.md), [Mosaico](docs/mosaico.md), [GUI review](docs/gui/review_fixes.md),
  [decisions](DECISIONS.md), [open items at the end of the event](TODO.md)
