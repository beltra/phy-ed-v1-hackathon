"""Replay a dataset episode through a trained policy, without a robot.

It goes through the same inference path as lerobot-rollout (`predict_action`) and reports:
  - per-joint mean absolute error between predicted and recorded actions (overfit or sanity check)
  - inference latency per control tick (p50 / p99 / max). It must stay well under 1/fps.

It catches broken checkpoints, feature-name mismatches (camera keys!) and slow inference
before you get to the arm.

Usage:
    uv run python tools/offline_eval.py POLICY_DIR DATASET_ROOT [--episode 0] [--device cuda]
"""

from __future__ import annotations

import argparse
import time

import numpy as np
import torch
from lerobot.common.control_utils import predict_action
from lerobot.configs.policies import PreTrainedConfig
from lerobot.datasets.lerobot_dataset import LeRobotDataset
from lerobot.policies.factory import get_policy_class, make_pre_post_processors


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("policy", help=".../checkpoints/last/pretrained_model")
    ap.add_argument("dataset")
    ap.add_argument("--episode", type=int, default=0)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")
    args = ap.parse_args()

    cfg = PreTrainedConfig.from_pretrained(args.policy)
    cfg.device = args.device
    policy = get_policy_class(cfg.type).from_pretrained(args.policy, config=cfg)
    policy.to(args.device).eval()
    pre, post = make_pre_post_processors(cfg, pretrained_path=args.policy, preprocessor_overrides={"device_processor": {"device": args.device}})
    ds = LeRobotDataset(repo_id="local/eval", root=args.dataset, episodes=[args.episode])

    want = set(cfg.input_features)
    have = {k for k in ds.meta.features if k.startswith("observation.")}
    if want - have:
        raise SystemExit(f"policy expects {sorted(want - have)} which the dataset lacks (camera names must match!)")

    dev = torch.device(args.device)
    policy.reset()
    preds, gts, lat = [], [], []
    for i in range(len(ds)):
        item = ds[i]
        obs = {}
        for k in want:
            v = item[k]
            if v.ndim == 3:  # CHW float [0,1] -> HWC uint8, like a camera frame
                v = (v.permute(1, 2, 0) * 255).byte()
            obs[k] = v.numpy()
        t0 = time.perf_counter()
        a = predict_action(obs, policy, dev, pre, post, use_amp=False, task=item["task"], robot_type=ds.meta.robot_type)
        if dev.type == "cuda":
            torch.cuda.synchronize()
        lat.append((time.perf_counter() - t0) * 1000)
        preds.append(a.squeeze(0).cpu().numpy() if hasattr(a, "cpu") else np.asarray(a))
        gts.append(item["action"].numpy())

    preds, gts, lat = np.array(preds), np.array(gts), np.array(lat[1:] or lat)
    names = ds.meta.features["action"].get("names") or [f"j{i}" for i in range(gts.shape[1])]
    print(f"episode {args.episode}: {len(gts)} frames @ {ds.meta.fps} fps, device {args.device}")
    for n, e in zip(names, np.abs(preds - gts).mean(0)):
        print(f"  {n:18s} MAE {e:7.2f}")
    budget = 1000 / ds.meta.fps
    print(f"latency ms: p50 {np.percentile(lat, 50):.1f}  p99 {np.percentile(lat, 99):.1f}  max {lat.max():.1f}  (budget {budget:.0f} ms/tick)")


if __name__ == "__main__":
    main()
