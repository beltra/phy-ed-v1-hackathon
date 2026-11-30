"""Merge the t3 figurine pick-and-place sets into one text-conditioned training set.
Reindeer episode 49 also removes the snowman from the table; dropped."""
from pathlib import Path
from lerobot.datasets import LeRobotDataset
from lerobot.datasets.dataset_tools import delete_episodes, merge_datasets
d = Path("/data/mosaico_vla/fig_vla")
load = lambda p: LeRobotDataset(f"local/{p.name}", root=p)
rein = d / "claudeo_bisio_pick_reindeer_t3_clean"
if not rein.exists():
    delete_episodes(load(d / "claudeo_bisio_pick_reindeer_t3"), [49], output_dir=rein, repo_id=f"local/{rein.name}")
parts = [load(rein), load(d / "claudeo_bisio_pick_snowman_t3"), load(d / "claudeo_bisio_pick_santa_t3")]
out = d / "claudeo_bisio_figurines_t3"
ds = merge_datasets(parts, output_repo_id=f"local/{out.name}", output_dir=out)
print(out.name, ds.meta.total_episodes, ds.meta.total_frames, list(ds.meta.tasks.index), flush=True)
