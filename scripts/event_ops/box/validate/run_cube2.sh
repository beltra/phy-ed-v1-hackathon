#!/bin/bash
cd ~/mosaico
for d in cube_tower_push cube_alt cube_tower_clean pegs_cube insert_rectangle; do
  until [ -f data/claudeo_bisio_$d/meta/info.json ] && { [ $d = cube_tower_push ] || [ $d = cube_alt ] || [ $d = cube_tower_clean ] || [ -f data/.ready_claudeo_bisio_$d ]; }; do sleep 30; done
  /usr/bin/time -f "maxrss_kB=%M" env -u LD_LIBRARY_PATH .venv/bin/python outputs/validate/validate_lowmem.py data/claudeo_bisio_$d --json outputs/validate/$d.json > outputs/validate/$d.log 2>&1
  echo "$d rc=$?" >> outputs/validate/summary.txt
done
echo CUBE2DONE >> outputs/validate/summary.txt
