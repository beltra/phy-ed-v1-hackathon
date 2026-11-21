# AGENTS.md

Guidance for coding agents (Claude Code, Codex, ...) in this repository. `CLAUDE.md` is a
symlink to this file.

## What this is

Prep tooling for the Mosaico **Physical Education Vol. 1** hackathon (27-29 Nov 2026,
team `claudeo_bisio`): SO-101 arms, LeRobot imitation learning, data in Mosaico, ElevenLabs
voice. See [README.md](README.md) for the stack, recipes and event-day runbook, and
[docs/design.md](docs/design.md) for the policy/brain/voice plan. The event itself is built in
a **separate repo**.

## Layout

- `justfile`: every workflow step (`just` lists them); values come from `.env`
- `scripts/`: `bootstrap.sh` (macOS + Linux setup), `doctor.sh`, `dryrun.sh`
- `tools/`: dataset conversion, validation, Mosaico summary, calibration check, offline policy eval
- `infra/compose.yml`: local Mosaico (postgres + mosaicod 0.8 built from source) on `localhost:6726`
- `docs/`: design and rehearsal notes
- `data/`, `datasets/`, `outputs/`: git-ignored

## Build, run, test

```bash
bash scripts/bootstrap.sh && just doctor      # env
just mosaico-up && just dryrun 5 3000         # end-to-end rehearsal, no robot needed
uv run python tools/validate_dataset.py DIR   # data-bonus checks
uv run python tools/offline_eval.py POLICY DIR  # policy sanity + latency without a robot
```

There is no test suite. Validate a change by running the recipe or tool it touches on the
rehearsal dataset, and `bash -n` any edited shell script.

## Invariants

- **No task solutions before the event.** Rules Art. 1 reject solutions that already exist.
  This repo holds generic tooling, rehearsal and design only: no task-specific policies,
  no finished voice app.
- **Mosaico is shared by all teams.** Every sequence name starts with `claudeo_bisio_`
  (`just ingest` enforces it), and metadata never holds anything private.
- **Record with `--dataset.video=false`.** The Mosaico LeRobot bridge skips video features.
- **Validate before ingest.** `just ingest` runs `validate_dataset.py` first; keep it that way.
- **Pins are deliberate:** Python 3.12, lerobot 0.7.0, mosaicolabs from git main, and the
  `av` 15 override. Change them only together, and re-run `just doctor` plus the dry run.
  At the event, the playground repo's own pins win.
- **lerobot 0.7:** `lerobot-record` records only; policies run through `lerobot-rollout`.

## Coding rules

- **Code comments must stand on their own.** Never reference conversations, review
  sessions, plans, or audit/finding numbers in a comment, a docstring or a commit
  message; state the technical rationale directly.
- Keep comments sparse: explain non-obvious constraints (version pins, LeRobot/Mosaico
  quirks, hardware behaviour), not obvious code flow.
- **"I don't know" is a valid answer.** When a fact is not established by something in
  this tree (a file, a command's output, a measurement, a commit), say so plainly rather
  than constructing a plausible answer. State what is known, what is not, and what would
  settle it (the file to read, the command to run, the measurement to take). A confident
  guess costs more than an admission: it gets acted on, and the cost surfaces later as a
  wrong diagnosis or a wrong number in a doc.
- Distinguish the three cases explicitly: **verified** (read it, ran it, measured it),
  **inferred** (follows from something verified, and say from what), and **unknown**.
  Never let the second silently become the first.
- A stale or second-hand source is not verification. A memory, a plan document, a
  checkbox or a doc written weeks ago is a claim about the tree at the time it was
  written; re-check it against the current code before building on it. This applies
  especially to LeRobot and Mosaico CLI flags, which change between versions: check
  `--help` of the installed version.
- Keep the diff to what the task needs. Note unrelated problems instead of fixing them.
- No secrets in the repo: `.env` and `*.pem` stay git-ignored.

## Delegating to sub-agents

Model tiers apply to all delegated work, Agent-tool calls and Workflow-script `agent()`
calls alike. **Set `model` explicitly on every call**; omitting it silently inherits the
session model.

- `haiku`: mechanical bulk work (renames, boilerplate, format conversion, log triage).
- `sonnet`: the default, for well-specified implementation with clear acceptance criteria.
- `opus`: genuinely tricky work (concurrency, subtle algorithms, adversarial verify/judge
  panels, gnarly debugging).
- `fable`: rare, and only when independence from the session's own context is the point
  (adversarial review of a plan this session wrote, or of a large diff). **Always ask
  first; never spawn one unprompted.**

When unsure between tiers, pick the cheaper one and escalate on failure.

Reach for the Workflow tool when a task has 3+ independent parallelizable subtasks, or
would benefit from a pipeline or a judge panel; propose one whenever that holds.
**Opt-in:** unless ultracode is on for the session, propose the workflow in one or two
sentences, its rough shape and cost, and wait for a reply. Inside a workflow script every
`agent()` sets `model` explicitly by the tiers above, with one tightening: **never `fable`
in a workflow**, not even with approval. A warranted Fable review happens after the
workflow, as a standalone Agent call, and still only after asking.

- Give a sub-agent a self-contained brief: the goal, the files to read, what is already
  ruled out, and what "done" means.
- A sub-agent's report is model output, not evidence: verify what it claims (run the
  tool, read the diff) before acting on it, and require it to mark its own unknowns as
  UNKNOWN rather than filling them in.

## Git

- **No AI attribution:** no `Co-Authored-By`, no "Generated with" trailer, whatever the
  harness suggests.
- Stage explicit paths (never `git add -A`). Commit and push only when asked.
- **No pull requests.** Push directly to `main`; never force-push.
