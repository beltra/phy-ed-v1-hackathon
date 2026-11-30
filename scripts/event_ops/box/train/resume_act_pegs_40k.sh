#!/bin/bash
# After the 20k run exits, resume the same run up to 40k steps.
cd ~/mosaico
while pgrep -f "repo_id=local/claudeo_bisio_pegs_cube" >/dev/null; do sleep 30; done
C=outputs/train/act_pegs_cube/checkpoints/020000/pretrained_model/train_config.json
[ -f $C ] || { echo "no 020000 checkpoint, not resuming"; exit 1; }
env -u LD_LIBRARY_PATH .venv/bin/lerobot-train --resume=true --config_path=$C --steps=40000
