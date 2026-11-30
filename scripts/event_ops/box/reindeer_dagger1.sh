#!/bin/bash
# Fine-tune the reindeer policy on its demos plus the reviewed DAgger corrections.
set -euo pipefail
cd ~/mosaico
LOG=outputs/logs/night_queue.log
note() { echo "$(date -u +%H:%M:%SZ) [reindeer_dagger1] $*" >> $LOG; }
EDIT="env -u LD_LIBRARY_PATH .venv/bin/lerobot-edit-dataset"
NEW=rollout_claudeo_bisio_pick_reindeer_t3_dagger_20261128_204842
# Corrections 1 and 4 have a hand in the scene and run 18-19 s; 2 is a wrong correction; 5 is
# dropped on the operator's review.
DROP="[1, 2, 4, 5]"
rm -rf data/tmp_rd_204842_kept data/tmp_rd_204842 data/claudeo_bisio_pick_reindeer_t3_dagger1
note "drop episodes $DROP from $NEW"
$EDIT --repo_id local/$NEW --root data/$NEW --new_repo_id local/tmp_rd_204842_kept --new_root data/tmp_rd_204842_kept \
  --operation.type delete_episodes --operation.episode_indices "$DROP" >> $LOG 2>&1
note "strip intervention"
$EDIT --repo_id local/tmp_rd_204842_kept --root data/tmp_rd_204842_kept --new_repo_id local/tmp_rd_204842 --new_root data/tmp_rd_204842 \
  --operation.type remove_feature --operation.feature_names "['intervention']" >> $LOG 2>&1
note "merge claudeo_bisio_pick_reindeer_t3_dagger1"
$EDIT --new_repo_id local/claudeo_bisio_pick_reindeer_t3_dagger1 --new_root data/claudeo_bisio_pick_reindeer_t3_dagger1 \
  --operation.type merge \
  --operation.repo_ids "['local/claudeo_bisio_pick_reindeer_t3', 'local/tmp_rd_204842']" \
  --operation.roots "['data/claudeo_bisio_pick_reindeer_t3', 'data/tmp_rd_204842']" >> $LOG 2>&1
python3 -c "import json;i=json.load(open('data/claudeo_bisio_pick_reindeer_t3_dagger1/meta/info.json'));print('reindeer merged episodes',i['total_episodes'],'frames',i['total_frames'])" >> $LOG
# Runs after the snowman fine-tune so the two do not share the GPU.
while pgrep -f "output_dir=outputs/train/act_pick_(santa_t3_aug|snowman_t3_dagger2)" >/dev/null || pgrep -f "bash outputs/snowman_dagger2.sh" >/dev/null; do sleep 60; done
while [ "$(awk '/MemAvailable/{print int($2/1048576)}' /proc/meminfo)" -lt 8 ]; do sleep 60; done
note "start act_pick_reindeer_t3_dagger1 (fine-tune from reindeer_t3_aug 030000)"
env -u LD_LIBRARY_PATH .venv/bin/lerobot-train \
  --policy.path=outputs/train/act_pick_reindeer_t3_aug/checkpoints/030000/pretrained_model \
  --dataset.repo_id=local/claudeo_bisio_pick_reindeer_t3_dagger1 --dataset.root=data/claudeo_bisio_pick_reindeer_t3_dagger1 \
  --dataset.image_transforms.enable=true --policy.device=cuda --policy.push_to_hub=false \
  --batch_size=8 --steps=10000 --save_freq=2500 \
  --output_dir=outputs/train/act_pick_reindeer_t3_dagger1 --job_name=act_pick_reindeer_t3_dagger1 \
  > outputs/logs/act_pick_reindeer_t3_dagger1.log 2>&1
note "end act_pick_reindeer_t3_dagger1 exit=$?"
