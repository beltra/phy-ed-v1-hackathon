#!/bin/bash
# Start SmolVLA only after the cube tower ACT run exits: sharing the GPU halves both runs.
export PATH=$HOME/.local/bin:$PATH
cd ~/mosaico
while pgrep -f "act_cube_tower_old" >/dev/null; do sleep 30; done
echo "tower run exited at $(date), starting smolvla" > outputs/logs/queue_smolvla.log
env -u LD_LIBRARY_PATH uv run lerobot-train --policy.path=lerobot/smolvla_base \
  --dataset.repo_id=local/claudeo_bisio_figurines --dataset.root=data/claudeo_bisio_figurines \
  --dataset.exclude_episodes=[21,29,30] --dataset.image_transforms.enable=true \
  --rename_map='{"observation.images.top": "observation.images.camera1", "observation.images.wrist": "observation.images.camera2"}' \
  --policy.device=cuda --policy.push_to_hub=false --batch_size=32 --steps=20000 --save_freq=5000 \
  --output_dir=outputs/train/smolvla_figurines --job_name=smolvla_figurines > outputs/logs/smolvla_figurines.log 2>&1
