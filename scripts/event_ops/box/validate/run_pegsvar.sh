#!/bin/bash
cd ~/mosaico
until [ -f data/.ready_claudeo_bisio_pegs_cube_var ]; do sleep 30; done
env -u LD_LIBRARY_PATH .venv/bin/python outputs/validate/validate_lowmem.py data/claudeo_bisio_pegs_cube_var --json outputs/validate/pegs_cube_var.json > outputs/validate/pegs_cube_var.log 2>&1
echo "pegs_cube_var rc=$?" >> outputs/validate/summary.txt
