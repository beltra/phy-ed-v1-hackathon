# Decisions

## D-001 (2026-11-27) The voice agent's LLM is the only decision-maker
The ElevenLabs agent picks tools; the VLM only answers questions; policies only execute skills.
Why: one place where intent lives, judged as "voice drives actions".
Rejected: a separate planner LLM in the brain (two decision-makers to reconcile).

## D-002 (2026-11-27) Plans run in the brain, not turn by turn in the LLM
`run_plan(steps)` hands a whole queue to the executor, which checks and retries on its own;
pause / resume / replace_next / stop edit it at skill boundaries.
Why: an LLM driving step by step tends to ask "shall I continue?", and nobody may answer
during a judged trial.
Rejected: one run_skill tool call per step.

## D-003 (2026-11-27) Runner A first: one lerobot-rollout process per skill
Cameras are free between skills, so perception opens the top camera itself.
Why: a second process cannot open a V4L2 camera that another process streams (verified on the
built-in webcam), and `--interactive` keeps hardware held between runs.
Rejected for now: embedding RolloutController in-process (deep lerobot internals). Runner B
(warm interactive + /vqa) is tried second and chosen by measurement.

## D-004 (2026-11-27) Narration via send_user_message, status via send_contextual_update
Events that must be spoken go in as "[robot event] ..." user messages; the agent is told they
come from the robot. Tools return immediately.
Rejected: a blocking run tool (agent silent for the whole skill, tool timeout unknown).

## D-005 (2026-11-27) Skill registry with an enum in the tool schema
`skills.yaml` holds the exact training task string; the LLM can only pick a skill id.

## D-006 (2026-11-27) Canned Mosaico queries; outcomes set at ingest
Mosaico metadata cannot be updated after ingest, so rollouts are ingested after the camera
check with `success`. query_mosaico has a fixed set of queries returning JSON.
