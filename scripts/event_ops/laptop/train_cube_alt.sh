#!/bin/bash
# ACT on cube_alt ("Place the next cube on the tower"), read from the T7 SSD.
cd ~/mosaico
# The dataset cache is about the size of the dataset; the laptop disk cannot hold it.
export HF_DATASETS_CACHE="/run/media/beltra/T7 Shield/0_hackaton-dataset/hf_datasets_cache"
uv run lerobot-train --dataset.repo_id=local/claudeo_bisio_cube_alt \
  "--dataset.root=/run/media/beltra/T7 Shield/0_hackaton-dataset/mosaico/data/claudeo_bisio_cube_alt" \
  --dataset.image_transforms.enable=true --policy.type=act --policy.device=cuda --policy.push_to_hub=false \
  --batch_size=8 --steps=30000 --save_freq=5000 \
  --output_dir=outputs/train/act_cube_alt --job_name=act_cube_alt > outputs/logs/act_cube_alt.log 2>&1
