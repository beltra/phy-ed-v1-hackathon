# AGENTS.md

Guidance for coding agents (Claude Code, Codex, ...) in this repository. `CLAUDE.md` is a
symlink to this file.

## What this is

Event repo of team `claudeo_bisio` at Mosaico **Physical Education Vol. 1** (27-29 Nov 2026):
the brain, perception and voice layer that drives an SO-101 arm. Prep tooling, recipes and
the design live in `~/mosaico` (`docs/design.md` there); policies are trained there with
`just train` and referenced from `skills.yaml` here.

Architecture: the ElevenLabs agent's LLM is the only decision-maker. It calls the tools in
`brain/tools.py`. A plan (`run_plan`) is executed by `brain/executor.py` without a human:
each skill runs through a runner (`lerobot-rollout`), then perception (a VLM on the static
camera) checks it, with one retry. Perception never drives the arm. Events go to a JSONL log
and are pushed into the voice conversation.

## Layout

- `skills.yaml`: the skill registry (id, exact task string, checkpoint, duration, check question)
- `brain/registry.py`, `events.py`, `runner.py`, `perception.py`, `executor.py`, `tools.py`:
  core; every backend sits behind a Protocol with a mock
- `brain/app.py`: wires backends from CLI flags; `brain/console.py`: text console over the tools
- `tests/`: pytest, mocks only, no hardware or network
- `logs/`: event logs (git-ignored)

## Build, run, test

```bash
uv sync
uv run pytest -q                     # must pass before every commit
uv run python -m brain.console       # text console, mock backends by default
```

## Invariants

- **The brain must never need a human mid-trial.** Any touch, reset, program restart or teleop
  during a judged trial is an intervention. Talking and starting a trial are allowed.
- **Mosaico is shared by all teams.** Sequence names start with `claudeo_bisio_`; metadata holds
  nothing private. Sequence metadata cannot be changed after ingest (no update action in the
  SDK), so a run's outcome is set when it is ingested. Never pass a list to a Mosaico query
  `eq` filter: it crashed the local mosaicod (exit 139), and the event server is shared.
- **Record with `--dataset.video=false`.** The Mosaico LeRobot bridge skips video features.
- **Pins match `~/mosaico`:** Python 3.12, lerobot 0.7.0, mosaicolabs from git main @59bbbde,
  `av` 15 override. Change them only together.
- **lerobot 0.7:** policies run through `lerobot-rollout`; on SIGINT it returns the arm to its
  start pose (about 3 s) and then disables torque.
- **Safety defaults stay:** stop is always reachable locally (key), not only through the LLM;
  pause and redirect act at skill boundaries only.
- **Hardware settings live in `~/mosaico/.env`** (arm ports and ids, camera indexes), where the
  arms are found and calibrated. `just arms` copies them here; `just demo` does it on every start.
- **Cameras:** one process per V4L2 camera. While a runner holds the cameras
  (`holds_cameras`), perception must not open them.

## Coding rules

- ASCII only in new or edited files.
- **Code comments must stand on their own.** Never reference conversations, review sessions,
  plans, or audit/finding numbers in a comment, a docstring or a commit message; state the
  technical rationale directly.
- Keep comments sparse: explain non-obvious constraints (version pins, LeRobot, Mosaico or
  ElevenLabs quirks, hardware behaviour), not obvious code flow.
- Explicit names; booleans as `use_*`, `enable_*`, `holds_*`, `is_*`.
- **"I don't know" is a valid answer.** When a fact is not established by something in this
  tree (a file, a command's output, a measurement, a commit), say so plainly. State what is
  known, what is not, and what would settle it.
- Distinguish **verified** (read it, ran it, measured it), **inferred** (say from what) and
  **unknown**. Never let the second silently become the first.
- A stale or second-hand source is not verification: re-check LeRobot, Mosaico and ElevenLabs
  APIs against the installed version (`--help`, the package source).
- Keep the diff to what the task needs. Note unrelated problems instead of fixing them.
- No secrets in the repo: `.env` stays git-ignored. Never print it; never put a key in code.

## TODO.md and DECISIONS.md

- `TODO.md` is the work list and must stay true. Start from it: find the item the work
  serves, or add one in the same commit. Name the item when briefing a sub-agent.
- Item format: at most four lines saying what is open, then `**Done when:**` with the check
  that closes it, then a pointer. Tags: `[HW]` needs the arm, `[KEY]` needs an API key.
- No history in items: measurements go in the commit message or `docs/`. A checkbox is a claim;
  a `[HW]` item closes only when a commit or doc records the run and its result.
- Closing: tick the item and move it to `docs/TODO_DONE.md` under `## Moved <date>` in the
  commit that lands the work. Never leave a `- [x]` in `TODO.md`.
- `DECISIONS.md`: one entry per architectural decision (D-NNN, date, decision, why, rejected
  alternatives).

## Delegating to sub-agents

Model tiers apply to all delegated work, Agent-tool calls and Workflow-script `agent()` calls
alike. **Set `model` explicitly on every call**; omitting it silently inherits the session model.

- `haiku`: mechanical bulk work (renames, boilerplate, format conversion, log triage).
- `sonnet`: the default, for well-specified implementation with clear acceptance criteria.
- `opus`: genuinely tricky work (concurrency, subtle algorithms, adversarial verify/judge
  panels, gnarly debugging).
- `fable`: rare, and only when independence from the session's own context is the point.
  **Always ask first; never spawn one unprompted.**

When unsure between tiers, pick the cheaper one and escalate on failure. Reach for the
Workflow tool when a task has 3+ independent parallelizable subtasks; unless ultracode is on,
propose it first and wait. Never `fable` inside a workflow.

- Give a sub-agent a self-contained brief: the goal, the files to read, what is ruled out,
  and what "done" means. Each sub-agent owns its files; shared files (`brain/app.py`,
  `pyproject.toml`, `TODO.md`) are integrated by the main session.
- A sub-agent's report is model output, not evidence: verify what it claims (run the tool,
  read the diff), and require it to mark its own unknowns as UNKNOWN.

## Git

- **No AI attribution:** no `Co-Authored-By`, no "Generated with" trailer.
- Stage explicit paths (never `git add -A`). Commit and push only when asked.
- **No pull requests.** Push directly to `main`; never force-push.
