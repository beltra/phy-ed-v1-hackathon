#!/bin/bash
cd ~/mosaico
for d in cube_push_v2 pick_snowman_t2 pick_santa_t2_dagger1 pick_snowman_t3_dagger2 cube_alt cube_tower_push cube_tower_clean; do
  while [ $(awk "/MemAvailable/{print int(\$2/1048576)}" /proc/meminfo) -lt 16 ]; do sleep 20; done
  env -u LD_LIBRARY_PATH .venv/bin/python tools/validate_dataset.py data/claudeo_bisio_$d --json outputs/validate/$d.json > outputs/validate/$d.log 2>&1
  echo "$d rc=$?" >> outputs/validate/summary.txt
done
echo ALLDONE >> outputs/validate/summary.txt
