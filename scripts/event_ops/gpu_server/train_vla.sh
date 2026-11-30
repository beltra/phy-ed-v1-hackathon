#!/usr/bin/env bash
# train_vla.sh <policy smolvla|pi05> <dataset_root> <run_name> <gpu> <steps> [batch]
set -euo pipefail
cd ~/mosaico
export HF_DATASETS_CACHE=$HOME/.cache/huggingface/datasets
pol=$1; root=$(realpath "$2"); run=$3; gpu=$4; steps=$5; batch=${6:-32}
common=(--dataset.repo_id=local/$(basename "$root") --dataset.root="$root"
  --policy.push_to_hub=false --policy.device=cuda --batch_size=$batch --steps=$steps
  --save_freq=2000 --log_freq=100 --num_workers=8
  --dataset.image_transforms.enable=true
  --output_dir=outputs/train/$run --job_name=$run)
if [ "$pol" = smolvla ]; then
  extra=(--policy.path=lerobot/smolvla_base --policy.scheduler_decay_steps=$steps
    --rename_map="{\"observation.images.top\": \"observation.images.camera1\", \"observation.images.wrist\": \"observation.images.camera2\"}")
else
  extra=(--policy.path=lerobot/pi05_base --policy.dtype=bfloat16 --policy.gradient_checkpointing=true
    --policy.scheduler_decay_steps=$steps)
fi
CUDA_VISIBLE_DEVICES=$gpu exec .venv/bin/lerobot-train "${common[@]}" "${extra[@]}"
