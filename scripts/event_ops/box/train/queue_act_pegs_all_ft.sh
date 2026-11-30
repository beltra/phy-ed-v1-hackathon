#!/bin/bash
# Wait for pegs_cube_var, merge it with pegs_cube, then fine-tune the 40k pegs ACT on the union.
cd ~/mosaico
until [ -f data/.ready_claudeo_bisio_pegs_cube_var ]; do sleep 30; done
M=data/claudeo_bisio_pegs_cube_all
if [ ! -f $M/meta/info.json ]; then
  env -u LD_LIBRARY_PATH .venv/bin/python - <<"PY" || exit 1
from pathlib import Path
from lerobot.datasets import LeRobotDataset
from lerobot.datasets.dataset_tools import merge_datasets
d = Path("data")
src = [LeRobotDataset(f"local/{n}", root=d / n) for n in ("claudeo_bisio_pegs_cube", "claudeo_bisio_pegs_cube_var")]
ds = merge_datasets(src, output_repo_id="local/claudeo_bisio_pegs_cube_all", output_dir=d / "claudeo_bisio_pegs_cube_all")
print("merged", ds.meta.total_episodes, ds.meta.total_frames, list(ds.meta.tasks.index))
PY
fi
BE=$(python3 -c "import json;i=json.load(open(\"$M/meta/info.json\"));print(i[\"total_episodes\"],i[\"total_frames\"])")
echo "merged dataset: $BE"
[ "$BE" = "70 36357" ] || { echo "unexpected counts, not training"; exit 1; }
env -u LD_LIBRARY_PATH .venv/bin/lerobot-train \
  --dataset.repo_id=local/claudeo_bisio_pegs_cube_all --dataset.root=$M \
  --policy.type=act --policy.pretrained_path=outputs/train/act_pegs_cube/checkpoints/040000/pretrained_model \
  --policy.device=cuda --policy.push_to_hub=false \
  --batch_size=8 --steps=20000 --save_freq=2500 --num_workers=6 \
  --output_dir=outputs/train/act_pegs_cube_all_ft --job_name=act_pegs_cube_all_ft
