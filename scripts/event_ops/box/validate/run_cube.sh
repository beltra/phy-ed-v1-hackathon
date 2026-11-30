#!/bin/bash
cd ~/mosaico
for d in cube_alt cube_tower_push cube_tower_clean; do
  while [ $(awk "/MemAvailable/{print int(\$2/1048576)}" /proc/meminfo) -lt 8 ]; do sleep 20; done
  ARROW_DEFAULT_MEMORY_POOL=system MALLOC_ARENA_MAX=2 env -u LD_LIBRARY_PATH .venv/bin/python tools/validate_dataset.py data/claudeo_bisio_$d --json outputs/validate/$d.json > outputs/validate/$d.log 2>&1
  echo "$d rc=$?" >> outputs/validate/summary.txt
done
echo CUBEDONE >> outputs/validate/summary.txt
