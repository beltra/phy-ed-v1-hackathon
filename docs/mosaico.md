# Mosaico queries

`brain/mosaico_q.py` implements `MosaicoQueries.run(query, skill) -> dict` for the voice
agent's `query_mosaico` tool. Constructor:

```python
MosaicoQueries(host=None, port=None, team=None, cache_ttl_s=15.0, client_factory=None,
               prep_dir=None, clock=time.monotonic)
# host/port default to MOSAICO_HOST / MOSAICO_PORT (localhost:6726); team to TEAM (claudeo_bisio);
# prep_dir to MOSAICO_PREP_DIR (~/mosaico), where validate_dataset.py and the mosaico CLI live.
```

Every result has `ok`, `source: "mosaico"`, `query`, `skill`, `latency_ms`; on failure
`ok: false` and `error`. Most also carry a one-line `summary` the agent can read out.

## Data model

- Demos: sequences `<skill.dataset>_episode_NNNNNN` without `eval: true`.
- Eval runs must not go into the event's shared Mosaico: `just demo robot` and `just voice-robot` do
  not pass `--ingest-rollouts`, so rollouts stay local. The mechanism below is for the local stack only.
- Rollouts: sequences with metadata `{eval: true, skill, success, checkpoint, recorded_at, attempt}`,
  created by `MosaicoQueries.ingest_rollout(dataset_root, skill, success, checkpoint, attempt)`
  (validates with `tools/validate_dataset.py`, then `mosaico inject lerobot --name
  claudeo_bisio_eval_<skill>_<UTC timestamp>`). The checkpoint is reduced to a run-name label
  (no absolute or home paths). Metadata cannot be edited after ingest, so the outcome is set there.
- Durations come from the sequence timestamp range; eval sequences are found with a server-side
  `with_user_metadata("eval", eq=True)` query, demos from the name listing.
- Cache: name listings are reused for `cache_ttl_s`; per-sequence records (small subset of the
  metadata) are immutable after ingest and kept for the life of the object. A new rollout
  becomes visible within the TTL (`ingest_rollout` clears the cache on the same instance).

## Queries and sample output (local stack, reindeer demos + 3 FAKE evals, see below)

- `overview`: `{"datasets": [{"dataset": "claudeo_bisio_pick_reindeer", "demos": 10, "total_minutes": 2.78}, ...], "total_demos": 15, "total_minutes": 3.44, "eval_runs": 3}`
- `demo_count`: `{"dataset": "claudeo_bisio_pick_reindeer", "demo_count": 10, "summary": "10 demos for pick_place_reindeer"}`
- `typical_duration`: `{"demo_count": 10, "median_s": 16.73, "mean_s": 16.66, "min_s": 14.27, "max_s": 19.77, "stdev_s": 1.5, "cv": 0.09}`
- `last_run`: `{"eval_runs": 3, "last_run": {"success": true, "duration_s": 15.77, "recorded_at": "2026-11-27T22:38:07+01:00", "checkpoint": "act_reindeer_pipetest/checkpoints/last", "attempt": 1}}`
- `success_rate`: `{"eval_runs": 3, "successes": 2, "success_rate": 0.667, "per_checkpoint": {"act_reindeer_pipetest/checkpoints/last": {"successes": 2, "runs": 3, "success_rate": 0.667}}}`
- `difficulty`: `{"label": "medium", "score": 1.0, "evidence": {"demo_count": 10, "eval_runs": 3, "success_rate": 0.667, "duration_cv": 0.09, "mean_attempts": 1.33}, "points": {"success_rate": 1, "duration_cv": 0, "demo_count": 2, "retries": 1}, "rule": "...", "confidence": "normal"}`
- No data: `last_run` / `success_rate` answer "no eval runs yet for <skill>"; `difficulty` for
  `pick_place_snowman` returns `label: null`, `notes: ["no eval runs yet", "no demos found"]`.

## Difficulty rule

Points per factor, 0 (easy) to 2 (hard); factors without evidence are omitted, not guessed:

| factor | 0 | 1 | 2 |
|---|---|---|---|
| success_rate (eval runs) | >= 0.8 | >= 0.5 | below |
| duration_cv (demos, needs 3+) | < 0.15 | < 0.30 | above |
| demo_count | >= 30 | >= 15 | below |
| retries (mean `attempt` over eval runs) | <= 1.0 | <= 1.5 | above |

Label from the mean of the present factors: below 0.75 easy, below 1.5 medium, otherwise hard.
Without eval runs the result carries `confidence: "low"` and the note "no eval runs yet".
The thresholds are judgement calls, not calibrated against anything.

## Latency (measured, local stack, 15 sequences + 3 evals, this laptop)

First `overview` (cold: lists, fetches every sequence handler): ~1370 ms. A fresh instance's first
per-skill query (`difficulty`): ~100 ms. Warm (cached): 0 to 7 ms; a `last_run` that had to
refresh the eval list: 6.5 ms. Sequence listing itself is ~2 ms. Expect the cold cost to grow
roughly linearly with the number of sequences; construct `MosaicoQueries` early and call
`overview` once at startup to warm it. Not measured against the event's shared server.

## Local test data (FAKE)

The local stack (docker compose in `~/mosaico/infra`) holds, for testing only:

- `claudeo_bisio_pick_reindeer_episode_000000..9`: the real reindeer demos (ingested with `just ingest`).
- `claudeo_bisio_eval_test_pick_place_reindeer_<timestamp>_episode_000000` (3 sequences): FAKE
  rollouts. Each is a copy of one reindeer demo episode (3, 5, 7) with invented outcomes
  (success, failure with attempt 2, success), metadata includes `"fake": true`. They are in the
  LOCAL stack only and must never be ingested into the shared server. Remove with
  `client.sequence_delete(name)` before any real eval so they do not skew `success_rate`.
- `claudeo_bisio_pick_santa` and `claudeo_bisio_toys_test` in `~/mosaico/data` were not ingested
  (the latter has torn frames), so `pick_place_santa` reports 0 demos.

## Findings and UNKNOWN

- Verified: `with_user_metadata("_lerobot_.episode.tasks", eq="<task string>")` DOES match a
  value inside the stored list (10 of 10 reindeer episodes). `eq=[task]` (a list value) CRASHES
  mosaicod (panic "array values are not produced by SQL/JSON query compilers", container exit 139);
  never pass a list to `eq`. `eq=True` on a boolean key (`eval`) works.
- Verified: queries return sequence names only; metadata and duration need one
  `sequence_handler` RPC per sequence.
- Verified: a sequence handler's `user_metadata` includes large per-column stats; only a few
  fields are kept in the cache.
- UNKNOWN: behaviour and latency on the event's shared Mosaico server (size, auth, rate limits).
- UNKNOWN: whether the event server's mosaicod has the same panic on list `eq` (assume yes).
- UNKNOWN: how real `lerobot-rollout` datasets look when ingested (frames, timestamps); the
  fake evals reuse demo episodes, so eval durations are demo durations.
- UNKNOWN: whether `last_run` ordering by `recorded_at` matches wall-clock order when several
  recorders write; it assumes one machine's clock.
