#!/bin/bash
# Cube tower two-phase ACT: continue the laptop's 10k checkpoints for 5k steps each on the box.
export PATH=$HOME/.local/bin:$PATH
cd ~/mosaico
LOG=outputs/logs/night_queue.log
note() { echo "$(date -u +%H:%M:%SZ) [phases] $*" >> $LOG; }
wait_ram() { while [ "$(awk '/MemAvailable/{print int($2/1048576)}' /proc/meminfo)" -lt 8 ]; do sleep 60; done; }
note "waiting for laptop checkpoints"
while [ ! -f outputs/train/act_cube_tower_phase1_laptop10k/.ready ] || [ ! -f outputs/train/act_cube_tower_phase2_laptop10k/.ready ]; do sleep 30; done
while pgrep -f "tools/conv_fast/split_tower.py" >/dev/null; do sleep 15; done
ok() { python3 -c "import json,sys;i=json.load(open('data/claudeo_bisio_cube_tower_phase$1/meta/info.json'));sys.exit(0 if (i['total_episodes'],i['total_frames'])==($2,$3) else 1)" 2>/dev/null; }
if ! ok 1 91 27170 || ! ok 2 91 34762; then
  note "split"
  rm -rf data/claudeo_bisio_cube_tower_phase1 data/claudeo_bisio_cube_tower_phase2
  .venv/bin/python -I tools/conv_fast/split_tower.py data/claudeo_bisio_cube_tower_clean \
    data/claudeo_bisio_cube_tower_phase1 data/claudeo_bisio_cube_tower_phase2 >> $LOG 2>&1
fi
ok 1 91 27170 && ok 2 91 34762 || { note "split does not match the laptop (91/27170, 91/34762); stopping"; exit 1; }
env -u LD_LIBRARY_PATH .venv/bin/python -I tools/conv_fast/phase_stats.py \
  data/claudeo_bisio_cube_tower_phase1 data/claudeo_bisio_cube_tower_phase2 >> $LOG 2>&1 || { note "stats failed"; exit 1; }
for p in 1 2; do
  wait_ram; note "start act_cube_tower_phase$p (laptop 10k + 5k)"
  env -u LD_LIBRARY_PATH .venv/bin/lerobot-train \
    --policy.path=outputs/train/act_cube_tower_phase${p}_laptop10k/checkpoints/010000/pretrained_model \
    --dataset.repo_id=local/claudeo_bisio_cube_tower_phase$p --dataset.root=data/claudeo_bisio_cube_tower_phase$p \
    --dataset.image_transforms.enable=true --policy.device=cuda --policy.push_to_hub=false \
    --batch_size=8 --steps=5000 --save_freq=2500 \
    --output_dir=outputs/train/act_cube_tower_phase$p --job_name=act_cube_tower_phase$p > outputs/logs/act_cube_tower_phase$p.log 2>&1
  note "end act_cube_tower_phase$p exit=$?"
done
