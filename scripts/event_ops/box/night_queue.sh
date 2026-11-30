#!/bin/bash
# Night queue on the cloud box. Each job waits for its dataset's .ready_* marker, written by the
# laptop after a checksum-verified rsync. Jobs call .venv/bin directly: `uv run` would re-sync the
# environment to the lock file, and diffusers is installed outside it (lerobot[diffusion] extra).
export PATH=$HOME/.local/bin:$PATH
cd ~/mosaico
LOG=outputs/logs/night_queue.log
TRAIN="env -u LD_LIBRARY_PATH .venv/bin/lerobot-train"
note() { echo "$(date -u +%H:%M:%SZ) $*" >> $LOG; }
wait_for() { while [ ! -f "data/.ready_$1" ]; do sleep 30; done; }
# The box has 30 GB RAM; three or four training processes plus dataloader workers can reach it.
wait_ram() { while [ $(awk '/MemAvailable/ {print int($2/1048576)}' /proc/meminfo) -lt 8 ]; do sleep 60; done; }

santa() {
  wait_for claudeo_bisio_pick_santa_t3
  wait_ram; note "start act_pick_santa_t3_aug"
  $TRAIN --dataset.repo_id=local/claudeo_bisio_pick_santa_t3 --dataset.root=data/claudeo_bisio_pick_santa_t3 \
    --dataset.image_transforms.enable=true --policy.type=act --policy.device=cuda --policy.push_to_hub=false \
    --batch_size=8 --steps=30000 --save_freq=5000 \
    --output_dir=outputs/train/act_pick_santa_t3_aug --job_name=act_pick_santa_t3_aug > outputs/logs/act_pick_santa_t3_aug.log 2>&1
  note "end act_pick_santa_t3_aug exit=$?"
}

diffusion() {
  wait_for claudeo_bisio_cube_tower_clean
  wait_ram; note "start diffusion_cube_tower"
  $TRAIN --policy.type=diffusion --dataset.repo_id=local/claudeo_bisio_cube_tower_clean --dataset.root=data/claudeo_bisio_cube_tower_clean \
    --dataset.image_transforms.enable=true --policy.resize_shape=[240,320] --policy.crop_ratio=0.9 \
    --policy.device=cuda --policy.push_to_hub=false --batch_size=32 --steps=60000 --save_freq=10000 \
    --output_dir=outputs/train/diffusion_cube_tower --job_name=diffusion_cube_tower > outputs/logs/diffusion_cube_tower.log 2>&1
  note "end diffusion_cube_tower exit=$?"
}

smolvla() {
  wait_for claudeo_bisio_pick_santa_t3
  # Wait for every figurine ACT run so SmolVLA does not share the GPU with three other jobs.
  while pgrep -f "output_dir=outputs/train/act_pick_" >/dev/null; do sleep 60; done
  note "merge claudeo_bisio_figurines_t3"
  rm -rf data/claudeo_bisio_figurines_t3
  env -u LD_LIBRARY_PATH .venv/bin/lerobot-edit-dataset --new_repo_id local/claudeo_bisio_figurines_t3 --new_root data/claudeo_bisio_figurines_t3 \
    --operation.type merge \
    --operation.repo_ids "['local/claudeo_bisio_pick_snowman_t3_dagger1', 'local/claudeo_bisio_pick_reindeer_t3', 'local/claudeo_bisio_pick_santa_t3']" \
    --operation.roots "['data/claudeo_bisio_pick_snowman_t3_dagger1', 'data/claudeo_bisio_pick_reindeer_t3', 'data/claudeo_bisio_pick_santa_t3']" >> $LOG 2>&1
  wait_ram; note "start smolvla_figurines_t3"
  $TRAIN --policy.path=lerobot/smolvla_base --dataset.repo_id=local/claudeo_bisio_figurines_t3 --dataset.root=data/claudeo_bisio_figurines_t3 \
    --dataset.image_transforms.enable=true \
    --rename_map='{"observation.images.top": "observation.images.camera1", "observation.images.wrist": "observation.images.camera2"}' \
    --policy.device=cuda --policy.push_to_hub=false --batch_size=32 --steps=30000 --save_freq=5000 \
    --output_dir=outputs/train/smolvla_figurines_t3 --job_name=smolvla_figurines_t3 > outputs/logs/smolvla_figurines_t3.log 2>&1
  note "end smolvla_figurines_t3 exit=$?"
}

push() {
  wait_for push_odd
  # Lower priority than the santa run: start once it has finished.
  while pgrep -f "output_dir=outputs/train/act_pick_santa_t3_aug" >/dev/null || [ ! -f outputs/train/act_pick_santa_t3_aug/checkpoints/last/pretrained_model/model.safetensors ]; do sleep 60; done
  wait_ram; note "start act_cube_push2"
  $TRAIN --dataset.repo_id=local/claudeo_bisio_cube_tower_push --dataset.root=data/claudeo_bisio_cube_tower_push \
    --dataset.episodes=[9,11,13,15,17,19,21,23,25,27,29,31,33,35,37,39,41,43,45,47,49,51,53,55,57,59,61,63,65,67,69,71,73,75,77,79,81,83,85,87,89,91,93,95,97,99] \
    --dataset.image_transforms.enable=true --policy.type=act --policy.chunk_size=50 --policy.n_action_steps=50 \
    --policy.device=cuda --policy.push_to_hub=false --batch_size=8 --steps=30000 --save_freq=5000 \
    --output_dir=outputs/train/act_cube_push2 --job_name=act_cube_push2 > outputs/logs/act_cube_push2.log 2>&1
  note "end act_cube_push2 exit=$?"
}

note "night queue started"
santa & diffusion & smolvla & push &
wait
note "night queue finished"
