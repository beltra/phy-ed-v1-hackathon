#!/bin/bash
# Push v2 (tower already built, push only): diffusion as the main bet, ACT as the fallback.
set -uo pipefail
cd ~/mosaico
LOG=outputs/logs/night_queue.log
note() { echo "$(date -u +%H:%M:%SZ) [push_v2] $*" >> $LOG; }
TRAIN="env -u LD_LIBRARY_PATH .venv/bin/lerobot-train"
D=claudeo_bisio_cube_push_v2
wait_ram() { while [ "$(awk '/MemAvailable/{print int($2/1048576)}' /proc/meminfo)" -lt $1 ]; do sleep 60; done; }
while [ ! -f data/.ready_$D ]; do sleep 30; done
diffusion() {
  wait_ram 10
  note "start diffusion_cube_push_v2"
  $TRAIN --policy.type=diffusion --dataset.repo_id=local/$D --dataset.root=data/$D \
    --dataset.image_transforms.enable=true --policy.resize_shape=[240,320] --policy.crop_ratio=0.9 \
    --policy.device=cuda --policy.push_to_hub=false --batch_size=32 --steps=40000 --save_freq=5000 \
    --output_dir=outputs/train/diffusion_cube_push_v2 --job_name=diffusion_cube_push_v2 > outputs/logs/diffusion_cube_push_v2.log 2>&1
  note "end diffusion_cube_push_v2 exit=$?"
}
act() {
  sleep 120
  wait_ram 8
  note "start act_cube_push_v2"
  $TRAIN --policy.type=act --dataset.repo_id=local/$D --dataset.root=data/$D \
    --dataset.image_transforms.enable=true --policy.device=cuda --policy.push_to_hub=false \
    --batch_size=8 --steps=30000 --save_freq=5000 \
    --output_dir=outputs/train/act_cube_push_v2 --job_name=act_cube_push_v2 > outputs/logs/act_cube_push_v2.log 2>&1
  note "end act_cube_push_v2 exit=$?"
}
note "waiting for data done; starting branches"
diffusion & act &
wait
