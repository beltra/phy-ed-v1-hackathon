#!/bin/bash
cd ~/mosaico
V=outputs/validate
for s in pick_snowman_fixed pick_reindeer_fixed; do
  env -u LD_LIBRARY_PATH .venv/bin/python $V/validate_lowmem.py data/claudeo_bisio_$s --json $V/$s.json > $V/$s.log 2>&1
  echo "$s rc=$?" >> $V/summary.txt
done
WAIT_VALID=1 ONLY="claudeo_bisio_pick_reindeer_t3_dagger1 claudeo_bisio_pick_snowman_t3_dagger2 claudeo_bisio_pick_santa_t3_dagger1 claudeo_bisio_pick_snowman_fixed claudeo_bisio_pick_reindeer_fixed" outputs/ingest_event.sh
