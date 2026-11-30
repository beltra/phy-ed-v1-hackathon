# AGENTS.md

Guidance for coding agents (Claude Code, Codex, ...) in this repository. `CLAUDE.md` is a
symlink to this file.

## What this is

Team `claudeo_bisio`'s code from the Mosaico **Physical Education Vol. 1** hackathon (27-29 Nov
2026): data and training tooling for SO-101 arms with LeRobot and Mosaico, and the brain, voice
and GUI that drive the arm. See [README.md](README.md) for the stack, recipes and layout. The
event is over; this repo is the record of what was built.

Architecture: the ElevenLabs agent's LLM is the only decision-maker. It calls the tools in
`brain/tools.py`. A plan (`run_plan`) is executed by `brain/executor.py` without a human:
each skill runs through a runner (`lerobot-rollout`), then perception (a VLM on the static
camera) checks it, with one retry. Perception never drives the arm. Events go to a JSONL log
and are pushed into the voice conversation. Decisions are in `DECISIONS.md`.

## Build, run, test

```bash
bash scripts/bootstrap.sh && just doctor
uv run pytest -q                     # brain tests, mocks only; must pass before every commit
just gui-demo                        # GUI without keys or hardware
uv run python tools/validate_dataset.py DIR      # dataset checks
uv run python tools/offline_eval.py POLICY DIR   # policy sanity and latency without a robot
```

Validate a tooling change by running the recipe or tool it touches, and `bash -n` any edited
shell script. `scripts/event_ops/` holds one-off scripts kept verbatim from the event; do not
refactor them.

## Invariants

- **The brain must never need a human mid-trial.** Talking and starting a trial are allowed.
- **Record with `--dataset.video=false`.** The Mosaico LeRobot bridge skips video features.
- **Validate before ingest.** `just ingest` runs `validate_dataset.py` first.
- **Mosaico is shared.** Sequence names start with the team prefix; metadata holds nothing
  private and cannot be changed after ingest. Never pass a list to a Mosaico query `eq` filter:
  it crashed mosaicod 0.8 (exit 139).
- **Pins are deliberate:** Python 3.12, lerobot 0.7.0, mosaicolabs from git main @59bbbde, the
  `av` 15 override. Change them only together.
- **lerobot 0.7:** `lerobot-record` records only; policies run through `lerobot-rollout`, which
  on SIGINT returns the arm to its start pose (about 3 s) and then disables torque.
- **Safety:** stop is always reachable locally (key), not only through the LLM.
- **Cameras:** one process per V4L2 camera. While a runner holds the cameras
  (`holds_cameras`), perception must not open them.

## Coding rules

- **Code comments must stand on their own.** Never reference conversations, review sessions,
  plans, or audit/finding numbers in a comment, a docstring or a commit message.
- Keep comments sparse: explain non-obvious constraints (version pins, LeRobot, Mosaico or
  ElevenLabs quirks, hardware behaviour), not obvious code flow.
- **"I don't know" is a valid answer.** Distinguish **verified** (read it, ran it, measured it),
  **inferred** (say from what) and **unknown**. Re-check LeRobot, Mosaico and ElevenLabs APIs
  against the installed version (`--help`, the package source).
- Keep the diff to what the task needs. Note unrelated problems instead of fixing them.
- No secrets in the repo: `.env` and `*.pem` stay git-ignored. Never print `.env`.

## Git

- No AI attribution: no `Co-Authored-By`, no "Generated with" trailer.
- Stage explicit paths (never `git add -A`). Push directly to `main`; never force-push.
