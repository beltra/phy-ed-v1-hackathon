#!/bin/bash
# Resume push v2 diffusion with more dataloader workers: with 4 workers the run is CPU-bound on PNG decode.
cd ~/mosaico
R=outputs/train/diffusion_cube_push_v2
while [ ! -f $R/checkpoints/002500/training_state/training_step.json ]; do sleep 10; done
sleep 30
pkill -INT -f "job_name=diffusion_cube_push_v2"; sleep 20; pkill -f "job_name=diffusion_cube_push_v2"; sleep 5
pkill -f "outputs/push_diff_restart.sh"
echo "$(date -u +%H:%M:%SZ) [push_v2] resume diffusion_cube_push_v2 from 2500 with num_workers=6" >> outputs/logs/night_queue.log
env -u LD_LIBRARY_PATH .venv/bin/lerobot-train --config_path=$R/checkpoints/last/pretrained_model/train_config.json --resume=true --num_workers=6 \
  >> outputs/logs/diffusion_cube_push_v2.log 2>&1
echo "$(date -u +%H:%M:%SZ) [push_v2] end diffusion_cube_push_v2 exit=$?" >> outputs/logs/night_queue.log
