#!/bin/bash
cd ~/mosaico
until ! pgrep -f "[e]dit-dataset" >/dev/null; do sleep 20; done
env -u LD_LIBRARY_PATH .venv/bin/lerobot-edit-dataset --repo_id local/claudeo_bisio_cube_alt --root data/claudeo_bisio_cube_alt --new_repo_id local/claudeo_bisio_cube_alt_clean --new_root data/claudeo_bisio_cube_alt_clean --operation.type delete_episodes "--operation.episode_indices=[90]" > outputs/logs/cube_alt_clean.log 2>&1
until grep -q CUBE2DONE outputs/validate/summary.txt && ! pgrep -f "[r]un_snow.sh" >/dev/null; do sleep 30; done
d=cube_alt_clean
env -u LD_LIBRARY_PATH .venv/bin/python outputs/validate/validate_lowmem.py data/claudeo_bisio_$d --json outputs/validate/$d.json > outputs/validate/$d.log 2>&1
echo "$d rc=$?" >> outputs/validate/summary.txt
