#!/bin/bash
# Ingest the final claudeo_bisio demo set into the event Mosaico, one dataset at a time.
# Each recorded episode goes in exactly once: derived sets (merges, splits, trims, weighted
# copies, phase splits) are left out so nothing is a near-duplicate.
# Usage: MOSAICO_API_KEY=... outputs/ingest_event.sh [--dry-run]
set -uo pipefail
cd ~/mosaico
export MOSAICO_DAEMON_URL=${MOSAICO_DAEMON_URL:?set to the event Mosaico host:port}
DRY=${1:-}
L=outputs/logs/ingest_event.log
# name | source dir | skill | recorded_at (local, CET)
LIST="
claudeo_bisio_pick_snowman_t2|data/claudeo_bisio_pick_snowman_t2_clean|pick_place_snowman|2026-11-28T09:37+01:00
claudeo_bisio_pick_santa_t2_dagger1|data/claudeo_bisio_pick_santa_t2_dagger1|pick_place_santa|2026-11-28T12:05+01:00
claudeo_bisio_pick_reindeer_t3_dagger1|data/claudeo_bisio_pick_reindeer_t3_dagger1|pick_place_reindeer|2026-11-28T20:55+01:00
claudeo_bisio_pick_snowman_t3_dagger2|data/claudeo_bisio_pick_snowman_t3_dagger2|pick_place_snowman|2026-11-28T20:10+01:00
claudeo_bisio_pick_santa_t3_dagger1|data/claudeo_bisio_pick_santa_t3_dagger1|pick_place_santa|2026-11-28T21:47+01:00
claudeo_bisio_cube_tower_push_tower|data/claudeo_bisio_cube_tower_push_tower|stack_tower|2026-11-28T11:32+01:00
claudeo_bisio_cube_tower_push_push|data/claudeo_bisio_cube_tower_push_push|push_tower|2026-11-28T11:32+01:00
claudeo_bisio_cube_tower_clean|data/claudeo_bisio_cube_tower_clean|stack_tower|2026-11-28T16:32+01:00
claudeo_bisio_cube_push_v2|data/claudeo_bisio_cube_push_v2|push_tower|2026-11-28T22:18+01:00
claudeo_bisio_cube_act1|data/claudeo_bisio_cube_act1|stack_cube_1|2026-11-29T09:47+01:00
claudeo_bisio_cube_act2|data/claudeo_bisio_cube_act2|stack_cube_2|2026-11-29T09:47+01:00
claudeo_bisio_insert_rectangle|data/claudeo_bisio_insert_rectangle|place_rectangle_pegs|2026-11-28T20:37+01:00
claudeo_bisio_pegs_cube|data/claudeo_bisio_pegs_cube|place_rectangle_pegs|2026-11-29T10:28+01:00
claudeo_bisio_pick_snowman_fixed|data/claudeo_bisio_pick_snowman_fixed|pick_place_snowman|2026-11-29T11:45+01:00
claudeo_bisio_pick_reindeer_fixed|data/claudeo_bisio_pick_reindeer_fixed|pick_place_reindeer|2026-11-29T13:24+01:00
claudeo_bisio_pegs_cube_var|data/claudeo_bisio_pegs_cube_var|place_rectangle_pegs|2026-11-29T13:18+01:00
"
echo "$(date -Is) start $DRY" >> $L
echo "$LIST" | while IFS="|" read -r NAME SRC SKILL REC; do
  [ -n "$NAME" ] || continue
  if [ -n "${ONLY:-}" ] && ! echo " $ONLY " | grep -q " $NAME "; then continue; fi
  if grep -qx "$NAME" outputs/logs/ingest_event.done 2>/dev/null; then echo "$(date -Is) already ingested $NAME" | tee -a $L; continue; fi
  SHORT=${NAME#claudeo_bisio_}
  if [ -z "$DRY" ] && [ -f outputs/validate/$SHORT.log ] || [ -n "${WAIT_VALID:-}" ]; then
    until grep -q "OK: all episodes qualify" outputs/validate/$SHORT.log 2>/dev/null || [ -f outputs/validate/$SHORT.accepted ]; do
      grep -q "^$SHORT rc=[1-9]" outputs/validate/summary.txt 2>/dev/null && { echo "$(date -Is) SKIP $NAME: validation failed" | tee -a $L; continue 2; }
      sleep 30; done
  fi
  if [ ! -f "$SRC/meta/info.json" ]; then echo "$(date -Is) SKIP $NAME: $SRC missing" | tee -a $L; continue; fi
  META="{\"team\":\"claudeo_bisio\",\"dataset\":\"$NAME\",\"skill\":\"$SKILL\",\"recorded_at\":\"$REC\",\"recorder\":\"claudeo_bisio\"}"
  echo "$(date -Is) inject $NAME from $SRC $META" | tee -a $L
  env -u LD_LIBRARY_PATH .venv/bin/mosaico inject lerobot --name "$NAME" --metadata "$META" ${DRY:+--dry-run} "$SRC" >> $L 2>&1
  RC=$?; echo "$(date -Is) $NAME rc=$RC" | tee -a $L
  # episodes the validator rejects but that could not be cut from the dataset are removed after ingest
  if [ -z "$DRY" ] && [ $RC = 0 ] && [ -f outputs/validate/$SHORT.accepted ]; then
    DROP=$(sed -n "s/^drop: //p" outputs/validate/$SHORT.accepted)
    env -u LD_LIBRARY_PATH .venv/bin/python outputs/delete_seqs.py $(for e in $DROP; do printf "%s_episode_%06d " "$NAME" "$e"; done) >> $L 2>&1 || RC=1
    echo "$(date -Is) $NAME post-ingest drop [$DROP] rc=$RC" | tee -a $L
  fi
  [ -z "$DRY" ] && [ $RC = 0 ] && echo "$NAME" >> outputs/logs/ingest_event.done
done
echo "$(date -Is) end" >> $L
