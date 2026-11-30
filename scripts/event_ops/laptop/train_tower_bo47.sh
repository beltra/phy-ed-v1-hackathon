#!/bin/bash
# ACT on the cube_tower_clean episodes recorded with the orange/blue/dark cube set (47-92).
# Episodes 0-18 use a yellow cube and 19-46 a red cube, which the test scene does not have.
cd ~/mosaico
EPS=$(python3 -c "print('['+','.join(str(i) for i in range(47,93))+']')")
uv run lerobot-train --dataset.repo_id=local/claudeo_bisio_cube_tower_clean \
  "--dataset.root=/run/media/beltra/T7 Shield/0_hackaton-dataset/mosaico/data/claudeo_bisio_cube_tower_clean" \
  "--dataset.episodes=$EPS" --dataset.image_transforms.enable=true --policy.type=act --policy.device=cuda \
  --policy.push_to_hub=false --batch_size=8 --steps=30000 --save_freq=5000 \
  --output_dir=outputs/train/act_cube_tower_bo47 --job_name=act_cube_tower_bo47 > outputs/logs/act_cube_tower_bo47.log 2>&1
