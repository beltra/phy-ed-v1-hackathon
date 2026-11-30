#!/bin/bash
cd ~/mosaico
until [ -f data/.ready_claudeo_bisio_cube_tower_push ]; do sleep 30; done
until grep -q CUBE2DONE outputs/validate/summary.txt; do sleep 30; done
env -u LD_LIBRARY_PATH .venv/bin/python outputs/validate/validate_lowmem.py data/claudeo_bisio_cube_tower_push --json outputs/validate/cube_tower_push.json > outputs/validate/cube_tower_push.log 2>&1
echo "cube_tower_push rc=$?" >> outputs/validate/summary.txt
WAIT_VALID=1 ONLY="claudeo_bisio_cube_tower_push" outputs/ingest_event.sh
