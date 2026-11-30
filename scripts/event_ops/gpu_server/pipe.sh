#!/usr/bin/env bash
# pipe.sh <src_root> <run_name> <gpu> [wait_pid]: convert an image dataset to video, then train SmolVLA on it
set -euo pipefail
src=$1; run=$2; gpu=$3; wait_pid=${4:-}
cd ~/mosaico
export HF_DATASETS_CACHE=/data/mosaico_vla/hf_datasets_cache HF_HUB_OFFLINE=1
if [ -n "$wait_pid" ]; then while kill -0 "$wait_pid" 2>/dev/null; do sleep 10; done; fi
dst=${src}_vid
[ -f "$dst/meta/info.json" ] || { echo "convert start $(date +%T)"; .venv/bin/python tools/conv_fast/convert_to_video.py "$src" "$dst"; echo "convert done $(date +%T)"; }
du -sh "$dst"
./train_vla.sh smolvla "$dst" "$run" "$gpu" 20000 64
