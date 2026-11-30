#!/bin/bash
cd ~/mosaico
until grep -q CUBE2DONE outputs/validate/summary.txt && [ -f data/claudeo_bisio_pick_snowman_t3_dagger2_clean/meta/info.json ] && ! pgrep -f "[e]dit-dataset" >/dev/null; do sleep 30; done
d=pick_snowman_t3_dagger2_clean
env -u LD_LIBRARY_PATH .venv/bin/python outputs/validate/validate_lowmem.py data/claudeo_bisio_$d --json outputs/validate/$d.json > outputs/validate/$d.log 2>&1
echo "$d rc=$?" >> outputs/validate/summary.txt
