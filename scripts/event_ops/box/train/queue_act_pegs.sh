#!/bin/bash
# Wait for the pegs dataset to be decoded, then train ACT from scratch on it.
cd ~/mosaico
until [ -f data/.ready_claudeo_bisio_pegs_cube ]; do sleep 30; done
env -u LD_LIBRARY_PATH .venv/bin/lerobot-train \
  --dataset.repo_id=local/claudeo_bisio_pegs_cube --dataset.root=data/claudeo_bisio_pegs_cube \
  --policy.type=act --policy.device=cuda --policy.push_to_hub=false \
  --batch_size=8 --steps=20000 --save_freq=2500 --num_workers=6 \
  --output_dir=outputs/train/act_pegs_cube --job_name=act_pegs_cube
