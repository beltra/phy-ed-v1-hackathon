#!/bin/bash
# ACT on claudeo_bisio_pick_reindeer_fixed once it is decoded and the box has RAM to spare
cd ~/mosaico
D=data/claudeo_bisio_pick_reindeer_fixed; RUN=act_pick_reindeer_fixed_aug
until [ -f data/.ready_claudeo_bisio_pick_reindeer_fixed ]; do sleep 30; done
until [ $(awk "/MemAvailable/{print int(\$2/1048576)}" /proc/meminfo) -ge 10 ]; do sleep 30; done
env -u LD_LIBRARY_PATH .venv/bin/lerobot-train --dataset.repo_id=local/claudeo_bisio_pick_reindeer_fixed --dataset.root=$D \
  --policy.type=act --policy.device=cuda --policy.push_to_hub=false --batch_size=8 --steps=30000 --save_freq=5000 \
  --dataset.image_transforms.enable=true --output_dir=outputs/train/$RUN --job_name=$RUN > outputs/logs/$RUN.log 2>&1
echo "train rc=$?" >> outputs/logs/$RUN.log
