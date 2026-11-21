#!/usr/bin/env bash
# End-to-end rehearsal without a robot, on a public SO-101 dataset:
#   download -> video->images -> validate -> ingest into Mosaico -> summary -> short ACT train
# Usage: bash scripts/dryrun.sh [episodes=5] [steps=3000]
# Needs the local Mosaico stack (`just mosaico-up`) or MOSAICO_HOST pointing at one.
set -euo pipefail
cd "$(dirname "$0")/.."
EPS=${1:-5}
STEPS=${2:-3000}
SRC=datasets/svla_so101_pickplace
DST=datasets/pickplace_img${EPS}
RUN=dryrun_act_${EPS}ep
NAME=${TEAM:-claudeo_bisio}_dryrun_pickplace_$(date +%m%d%H%M)

step() { printf '\n\033[1;34m[%s] %s\033[0m\n' "$(date +%T)" "$*"; }

step "1/6 download lerobot/svla_so101_pickplace (86 MB)"
[ -f "$SRC/meta/info.json" ] || uv run hf download lerobot/svla_so101_pickplace --repo-type dataset --local-dir "$SRC"

step "2/6 convert first $EPS episodes to PNG-in-parquet (what --dataset.video=false records)"
[ -f "$DST/meta/info.json" ] || uv run python tools/video_to_images.py "$SRC" "$DST" --episodes $(seq 0 $((EPS - 1)))

step "3/6 validate against the data-bonus rules"
uv run python tools/validate_dataset.py "$DST"

step "4/6 ingest into Mosaico as ${NAME}_episode_NNNNNN"
just ingest "$DST" "$NAME" '{"source":"lerobot/svla_so101_pickplace","purpose":"dryrun"}'

step "5/6 summary from Mosaico"
uv run python tools/mosaico_summary.py

step "6/6 train ACT for $STEPS steps"
rm -rf "outputs/train/$RUN"
time just train "$DST" "$RUN" "$STEPS" 8 --save_freq="$STEPS" --log_freq=500
ls "outputs/train/$RUN/checkpoints/"*/pretrained_model
step "done: policy at outputs/train/$RUN/checkpoints/last/pretrained_model"
