#!/bin/bash
# Push v2 diffusion, alone on the GPU: the night run was OOM-killed while sharing RAM.
cd ~/mosaico
mv outputs/train/diffusion_cube_push_v2 outputs/train/diffusion_cube_push_v2_oom 2>/dev/null
echo "$(date -u +%H:%M:%SZ) [push_v2] restart diffusion_cube_push_v2 alone after OOM, save 2500" >> outputs/logs/night_queue.log
env -u LD_LIBRARY_PATH .venv/bin/lerobot-train --policy.type=diffusion --dataset.repo_id=local/claudeo_bisio_cube_push_v2 --dataset.root=data/claudeo_bisio_cube_push_v2 \
  --dataset.image_transforms.enable=true --policy.resize_shape=[240,320] --policy.crop_ratio=0.9 --policy.device=cuda --policy.push_to_hub=false \
  --batch_size=32 --steps=40000 --save_freq=2500 --output_dir=outputs/train/diffusion_cube_push_v2 --job_name=diffusion_cube_push_v2 \
  > outputs/logs/diffusion_cube_push_v2.log 2>&1
echo "$(date -u +%H:%M:%SZ) [push_v2] end diffusion_cube_push_v2 exit=$?" >> outputs/logs/night_queue.log
