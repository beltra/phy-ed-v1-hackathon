#!/bin/bash
# split cube_alt by act and cube_tower_push by parity, then validate each half
cd ~/mosaico
V=outputs/validate; PY="env -u LD_LIBRARY_PATH .venv/bin/python"
val() { $PY $V/validate_lowmem.py data/claudeo_bisio_$1 --json $V/$1.json > $V/$1.log 2>&1; echo "$1 rc=$?" >> $V/summary.txt; }
A1=$(sed -n 1p outputs/cube_alt.lists); A2=$(sed -n 2p outputs/cube_alt.lists)
$PY outputs/split_lists.py data/claudeo_bisio_cube_alt claudeo_bisio_cube_act1=$A1 claudeo_bisio_cube_act2=$A2 > outputs/logs/split_cube_alt.log 2>&1 && { val cube_act1; val cube_act2; }
until [ -f data/.ready_claudeo_bisio_cube_tower_push ]; do sleep 30; done
$PY outputs/split_lists.py data/claudeo_bisio_cube_tower_push claudeo_bisio_cube_tower_push_tower=even claudeo_bisio_cube_tower_push_push=odd > outputs/logs/split_cube_tower_push.log 2>&1 && { val cube_tower_push_tower; val cube_tower_push_push; }
echo SPLITSDONE >> $V/summary.txt
