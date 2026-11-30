#!/bin/bash
# Merge snowman t3 demos with the usable DAgger corrections and train ACT on the result.
set -e
export PATH=$HOME/.local/bin:$PATH
cd ~/mosaico
LOG=outputs/logs/snow_dagger_prep.log
R() { env -u LD_LIBRARY_PATH uv run lerobot-edit-dataset "$@" >> $LOG 2>&1; }
P=rollout_claudeo_bisio_pick_snowman_t3_dagger_20261128
rm -rf data/tmp_sd_*
# DAgger datasets carry an `intervention` column the demos do not have.
for s in 165342 165628 170220; do
  R --repo_id local/sd_$s --root data/${P}_$s --new_repo_id local/tmp_sd_$s --new_root data/tmp_sd_$s \
    --operation.type remove_feature --operation.feature_names "['intervention']"
done
# 16:56 session: episode 4 drives back closed and empty, episode 9 is a broken take.
R --repo_id local/tmp_sd_165628 --root data/tmp_sd_165628 --new_repo_id local/tmp_sd_165628b --new_root data/tmp_sd_165628b \
  --operation.type delete_episodes --operation.episode_indices "[4, 9]"
rm -rf data/claudeo_bisio_pick_snowman_t3_dagger1
R --new_repo_id local/claudeo_bisio_pick_snowman_t3_dagger1 --new_root data/claudeo_bisio_pick_snowman_t3_dagger1 \
  --operation.type merge \
  --operation.repo_ids "['local/claudeo_bisio_pick_snowman_t3', 'local/tmp_sd_165342', 'local/tmp_sd_165628b', 'local/tmp_sd_170220']" \
  --operation.roots "['data/claudeo_bisio_pick_snowman_t3', 'data/tmp_sd_165342', 'data/tmp_sd_165628b', 'data/tmp_sd_170220']"
python3 -c "import json;i=json.load(open('data/claudeo_bisio_pick_snowman_t3_dagger1/meta/info.json'));print('merged', i['total_episodes'], 'eps', i['total_frames'], 'frames')" >> $LOG
env -u LD_LIBRARY_PATH just train data/claudeo_bisio_pick_snowman_t3_dagger1 act_pick_snowman_t3_dagger1 30000 8 \
  --dataset.image_transforms.enable=true > outputs/logs/act_pick_snowman_t3_dagger1.log 2>&1
