# Datasets: where they are and what goes to the event Mosaico

Inventory taken 2026-11-29 ~10:45 CET. "Box" is the cloud box (`ssh hackathon`), which reaches the
event Mosaico on the AWS private network, so the box is where we ingest from.
The laptop uplink is about 1 MB/s, so datasets travel as video (`scripts/event_ops/laptop/ship_via_video.sh`,
about 40x smaller) and are decoded back to images on the box.

## Rule: every recorded episode goes in once

The data bonus rejects near-duplicates, and many of our datasets are derived from others.
Only one copy of each recorded episode is ingested, preferring the set that also holds the
DAgger corrections.

| ingest as | source on the box | eps | derived sets left out |
|---|---|---|---|
| `claudeo_bisio_pick_reindeer_t2` | already in Mosaico | 32 | |
| `claudeo_bisio_pick_snowman_t2` | `pick_snowman_t2_clean` (eps 21, 29, 30 dropped: hand in view, extra object) | 29 | `figurines` (merge of the t2 sets) |
| `claudeo_bisio_pick_santa_t2_dagger1` | same | 51 | `pick_santa_t2` (subset) |
| `claudeo_bisio_pick_reindeer_t3_dagger1` | same | 58 | `pick_reindeer_t3` (subset) |
| `claudeo_bisio_pick_snowman_t3_dagger2` | same; sequences `_episode_000072` and `_000076` (2.9 s < 3 s) deleted right after ingest, because `lerobot-edit-dataset delete_episodes` fails on this merged set (parquet schema mismatch) | 79 | `pick_snowman_t3`, `_dagger1` (subsets) |
| `claudeo_bisio_pick_santa_t3_dagger1` | same | 58 | `pick_santa_t3` (subset), `_dagger1_w4` (corrections repeated) |
| `claudeo_bisio_cube_tower_push_tower` / `_push` | even / odd episodes of `cube_tower_push` (re-shipped from the SSD: the first box copy had only 57 of 100 episodes in its parquet files although `info.json` said 100). Every even episode is 655-1259 frames, every odd one 237-635 | 50 + 50 | |
| `claudeo_bisio_cube_tower_clean` | same | 93 | `cube_tower` (6 bad eps, SSD only), `cube_tower_phase1/2` (splits) |
| `claudeo_bisio_cube_push_v2` | same | 50 | `cube_push_v2_trim`, `_trim_hold` (trimmed copies) |
| `claudeo_bisio_cube_act1` / `_act2` | `cube_alt` split by act (`stack_cube_1` / `stack_cube_2`), lists in `scripts/event_ops/box/cube_alt.lists` on the box; ep 90 (the arm barely moves) in neither | 50 + 49 | `cube_alt` itself |
| `claudeo_bisio_insert_rectangle` | same | 13 | |
| `claudeo_bisio_pegs_cube` | same | 40 | `pegs_cube.broken-20261129` (corrupt parquet, laptop) |

Added to the list on 2026-11-29 (validated, not ingested yet): `claudeo_bisio_pick_snowman_fixed`
(30 eps), `claudeo_bisio_pick_reindeer_fixed` (30 eps) and `claudeo_bisio_pegs_cube_var` (30 eps, a
separate pegs recording; the box copy was re-shipped at 14:20 after its metadata changed on the laptop). "Fixed" means the figurine's pick point was
barely varied while recording, unlike the t2/t3 sets that spread it over the table.

Not ingested: our eval runs (the 9 the brain had ingested were deleted on 2026-11-29 on request; `--ingest-rollouts` adds new ones), the `rollout_*` sets (policy rollouts, unscored, many empty; DAgger corrections are
already inside the `_dagger` sets), `tmp_*` on the box, the empty `pick_santa` on the laptop.

## In the event Mosaico (listed 2026-11-29 15:27)

779 sequences in 16 datasets: `pick_reindeer_t2` 32, `pick_reindeer_t3_dagger1` 58, `pick_reindeer_fixed` 30,
`pick_snowman_t2` 29, `pick_snowman_t3_dagger2` 79, `pick_snowman_fixed` 30, `pick_santa_t2_dagger1` 51,
`pick_santa_t3_dagger1` 58, `cube_tower_push_tower` 50, `cube_tower_push_push` 50, `cube_act1` 50,
`cube_act2` 49, `cube_tower_clean` 93, `cube_push_v2` 50, `pegs_cube` 40, `pegs_cube_var` 30. No eval runs.
Validated but left out by choice: `insert_rectangle`.

## Running it

`scripts/event_ops/box/ingest_event.sh` on the box holds the list above and ingests sequentially.
It keeps `outputs/logs/ingest_event.done` so a rerun skips what is in, and with `WAIT_VALID=1`
waits for `outputs/validate/<name>.log` to say "OK: all episodes qualify".

```bash
# on the box; the key comes from .env on the laptop, never written to disk
MOSAICO_API_KEY=... WAIT_VALID=1 outputs/ingest_event.sh           # everything not yet in
MOSAICO_API_KEY=... ONLY="claudeo_bisio_cube_alt" outputs/ingest_event.sh
```

Measured: about 5.5 s per figurine episode (snowman_t2 29 eps in 2:39, santa_t2_dagger1 51 eps in 4:44).

`info.json` is not proof a copy is complete: count `episode_index` values in `data/*/*.parquet`
before ingesting (done for every source above on 2026-11-29; only `cube_tower_push` was short).

## Validation on the box

`tools/validate_dataset.py` grew to about 20 GB on the big cube sets and OOMed the box (30 GB
shared with training). `outputs/validate/validate_lowmem.py` on the box is the same checks with the
image columns read in 16-row batches (1 GB peak, same verdict on `insert_rectangle`).

## cube_alt is not strictly alternating

The act order flips after episodes 30, 52, 71 and 89 (e.g. 31 and 32 are both act 2), so a plain
even/odd split puts about half the episodes in the wrong act. The lists reproduce the act1/act2 split
on the SSD (matched by episode length, and by actions for 52/53, which have equal length).

## skills.yaml mismatch (open)

`skills.yaml` names datasets that are not ingested under those names: `cube_push_v2_trim_hold` (use `cube_push_v2`; its
durations are longer), `pick_snowman_t3` and `pick_santa_t2` (now `_t3_dagger2`, `_t2_dagger1`).
Until changed, those skills find no demos in Mosaico, so `count`/`difficulty` answers report none
and `with_demo_durations` should keep the `duration_s` from `skills.yaml` (inferred from
`brain/app.py`, not run against the event server).
