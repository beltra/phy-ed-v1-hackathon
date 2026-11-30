#!/bin/bash
# Reindeer ACT trained from scratch on the 58-episode DAgger set (same recipe as dagger1: 30k, aug).
set -uo pipefail
cd ~/mosaico
LOG=outputs/logs/night_queue.log
note() { echo "$(date -u +%H:%M:%SZ) [reindeer_dagger1_30k] $*" >> $LOG; }
while pgrep -f "output_dir=outputs/train/act_pick_(reindeer_t3_dagger1 |snowman_t3_dagger2_30k|santa_t3_dagger1)" >/dev/null || pgrep -f "bash outputs/(reindeer_dagger1|snowman_dagger2_30k|santa_dagger1)\.sh" >/dev/null; do sleep 60; done
while [ "$(awk '/MemAvailable/{print int($2/1048576)}' /proc/meminfo)" -lt 8 ]; do sleep 60; done
note "start act_pick_reindeer_t3_dagger1_30k"
env -u LD_LIBRARY_PATH .venv/bin/lerobot-train --policy.type=act \
  --dataset.repo_id=local/claudeo_bisio_pick_reindeer_t3_dagger1 --dataset.root=data/claudeo_bisio_pick_reindeer_t3_dagger1 \
  --dataset.image_transforms.enable=true --policy.device=cuda --policy.push_to_hub=false \
  --batch_size=8 --steps=30000 --save_freq=5000 \
  --output_dir=outputs/train/act_pick_reindeer_t3_dagger1_30k --job_name=act_pick_reindeer_t3_dagger1_30k \
  > outputs/logs/act_pick_reindeer_t3_dagger1_30k.log 2>&1
note "end act_pick_reindeer_t3_dagger1_30k exit=$?"
