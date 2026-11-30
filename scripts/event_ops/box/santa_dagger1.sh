#!/bin/bash
# Santa ACT from scratch on its demos plus the reviewed DAgger corrections (30k, aug).
set -euo pipefail
cd ~/mosaico
LOG=outputs/logs/night_queue.log
note() { echo "$(date -u +%H:%M:%SZ) [santa_dagger1] $*" >> $LOG; }
EDIT="env -u LD_LIBRARY_PATH .venv/bin/lerobot-edit-dataset"
NEW=rollout_claudeo_bisio_pick_santa_t3_dagger_20261128_214233
# Corrections 2 and 8 end with Santa dropped on the table while the arm returns home.
DROP="[2, 8]"
while [ ! -f data/.ready_$NEW ]; do sleep 30; done
rm -rf data/tmp_sa_214233_kept data/tmp_sa_214233 data/claudeo_bisio_pick_santa_t3_dagger1
note "drop episodes $DROP from $NEW"
$EDIT --repo_id local/$NEW --root data/$NEW --new_repo_id local/tmp_sa_214233_kept --new_root data/tmp_sa_214233_kept \
  --operation.type delete_episodes --operation.episode_indices "$DROP" >> $LOG 2>&1
$EDIT --repo_id local/tmp_sa_214233_kept --root data/tmp_sa_214233_kept --new_repo_id local/tmp_sa_214233 --new_root data/tmp_sa_214233 \
  --operation.type remove_feature --operation.feature_names "['intervention']" >> $LOG 2>&1
note "merge claudeo_bisio_pick_santa_t3_dagger1"
$EDIT --new_repo_id local/claudeo_bisio_pick_santa_t3_dagger1 --new_root data/claudeo_bisio_pick_santa_t3_dagger1 \
  --operation.type merge \
  --operation.repo_ids "['local/claudeo_bisio_pick_santa_t3', 'local/tmp_sa_214233']" \
  --operation.roots "['data/claudeo_bisio_pick_santa_t3', 'data/tmp_sa_214233']" >> $LOG 2>&1
python3 -c "import json;i=json.load(open('data/claudeo_bisio_pick_santa_t3_dagger1/meta/info.json'));print('santa merged episodes',i['total_episodes'],'frames',i['total_frames'])" >> $LOG
# One figurine ACT run at a time: wait for the reindeer fine-tune and the snowman 30k run.
while pgrep -f "output_dir=outputs/train/act_pick_(reindeer_t3_dagger1 |snowman_t3_dagger2_30k)" >/dev/null || pgrep -f "bash outputs/(reindeer_dagger1|snowman_dagger2_30k)\.sh" >/dev/null; do sleep 60; done
while [ "$(awk '/MemAvailable/{print int($2/1048576)}' /proc/meminfo)" -lt 8 ]; do sleep 60; done
note "start act_pick_santa_t3_dagger1"
set +e
env -u LD_LIBRARY_PATH .venv/bin/lerobot-train --policy.type=act \
  --dataset.repo_id=local/claudeo_bisio_pick_santa_t3_dagger1 --dataset.root=data/claudeo_bisio_pick_santa_t3_dagger1 \
  --dataset.image_transforms.enable=true --policy.device=cuda --policy.push_to_hub=false \
  --batch_size=8 --steps=30000 --save_freq=5000 \
  --output_dir=outputs/train/act_pick_santa_t3_dagger1 --job_name=act_pick_santa_t3_dagger1 \
  > outputs/logs/act_pick_santa_t3_dagger1.log 2>&1
note "end act_pick_santa_t3_dagger1 exit=$?"
