#!/bin/bash
# Fine-tune the snowman DAgger policy on its data plus the latest DAgger corrections.
set -euo pipefail
cd ~/mosaico
LOG=outputs/logs/night_queue.log
note() { echo "$(date -u +%H:%M:%SZ) [snowman_dagger2] $*" >> $LOG; }
EDIT="env -u LD_LIBRARY_PATH .venv/bin/lerobot-edit-dataset"
NEW=rollout_claudeo_bisio_pick_snowman_t3_dagger_20261128_200345
note "strip intervention from $NEW"
rm -rf data/tmp_sd_200345 data/claudeo_bisio_pick_snowman_t3_dagger2
$EDIT --repo_id local/$NEW --root data/$NEW --new_repo_id local/tmp_sd_200345 --new_root data/tmp_sd_200345 \
  --operation.type remove_feature --operation.feature_names "['intervention']" >> $LOG 2>&1
# claudeo_bisio_pick_snowman_t3_dagger1 (itself a merge) keeps all episode rows in meta/episodes file-000
# but its rows point at file-001/002; the merge tool follows those pointers. Merge from a copy whose
# pointers are corrected; data files are symlinked, the original stays untouched.
FIX=data/tmp_snowman_dagger1_fixmeta
rm -rf $FIX && mkdir -p $FIX/data && cp -r data/claudeo_bisio_pick_snowman_t3_dagger1/meta $FIX/
ln -s ~/mosaico/data/claudeo_bisio_pick_snowman_t3_dagger1/data/chunk-000 $FIX/data/chunk-000
env -u LD_LIBRARY_PATH .venv/bin/python -c "
import pandas as pd
p='$FIX/meta/episodes/chunk-000/file-000.parquet'
e=pd.read_parquet(p); e['meta/episodes/chunk_index']=0; e['meta/episodes/file_index']=0; e.to_parquet(p)
"
note "merge claudeo_bisio_pick_snowman_t3_dagger2"
$EDIT --new_repo_id local/claudeo_bisio_pick_snowman_t3_dagger2 --new_root data/claudeo_bisio_pick_snowman_t3_dagger2 \
  --operation.type merge \
  --operation.repo_ids "['local/tmp_snowman_dagger1_fixmeta', 'local/tmp_sd_200345']" \
  --operation.roots "['data/tmp_snowman_dagger1_fixmeta', 'data/tmp_sd_200345']" >> $LOG 2>&1
python3 -c "import json;i=json.load(open('data/claudeo_bisio_pick_snowman_t3_dagger2/meta/info.json'));print('merged episodes',i['total_episodes'],'frames',i['total_frames'])" >> $LOG
# The reindeer and santa runs have priority: start only after both have ended.
while pgrep -f "output_dir=outputs/train/act_pick_(reindeer_t3_aug|santa_t3_aug)" >/dev/null; do sleep 60; done
while [ "$(awk '/MemAvailable/{print int($2/1048576)}' /proc/meminfo)" -lt 8 ]; do sleep 60; done
note "start act_pick_snowman_t3_dagger2 (fine-tune from dagger1 030000)"
env -u LD_LIBRARY_PATH .venv/bin/lerobot-train \
  --policy.path=outputs/train/act_pick_snowman_t3_dagger1/checkpoints/030000/pretrained_model \
  --dataset.repo_id=local/claudeo_bisio_pick_snowman_t3_dagger2 --dataset.root=data/claudeo_bisio_pick_snowman_t3_dagger2 \
  --dataset.image_transforms.enable=true --policy.device=cuda --policy.push_to_hub=false \
  --batch_size=8 --steps=10000 --save_freq=2500 \
  --output_dir=outputs/train/act_pick_snowman_t3_dagger2 --job_name=act_pick_snowman_t3_dagger2 \
  > outputs/logs/act_pick_snowman_t3_dagger2.log 2>&1
note "end act_pick_snowman_t3_dagger2 exit=$?"
