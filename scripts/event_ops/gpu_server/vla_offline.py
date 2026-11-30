"""Open-loop check of a SmolVLA checkpoint on recorded episodes, fed the robot's raw camera keys."""
import sys, time
import numpy as np, torch
from lerobot.common.control_utils import predict_action
from lerobot.configs.policies import PreTrainedConfig
from lerobot.datasets.lerobot_dataset import LeRobotDataset
from lerobot.policies.factory import get_policy_class, make_pre_post_processors

ckpt, root = sys.argv[1], sys.argv[2]
eps = [int(x) for x in sys.argv[3].split(",")]
task_override = sys.argv[4] if len(sys.argv) > 4 else None
cfg = PreTrainedConfig.from_pretrained(ckpt); cfg.device = "cuda"
policy = get_policy_class(cfg.type).from_pretrained(ckpt, config=cfg).to("cuda").eval()
pre, post = make_pre_post_processors(cfg, pretrained_path=ckpt, preprocessor_overrides={"device_processor": {"device": "cuda"}})
dev = torch.device("cuda")
keys = ["observation.state", "observation.images.top", "observation.images.wrist"]
for ep in eps:
    ds = LeRobotDataset(repo_id="local/eval", root=root, episodes=[ep])
    policy.reset(); preds, gts = [], []
    task = task_override or ds[0]["task"]
    for i in range(len(ds)):
        item = ds[i]; obs = {}
        for k in keys:
            v = item[k]
            if v.ndim == 3:
                v = (v.permute(1, 2, 0) * 255).byte()
            obs[k] = v.numpy()
        a = predict_action(obs, policy, dev, pre, post, use_amp=False, task=task, robot_type=ds.meta.robot_type)
        preds.append(a.squeeze(0).cpu().numpy()); gts.append(item["action"].numpy())
    p, g = np.array(preds), np.array(gts)
    mae = np.abs(p - g).mean(0)
    print(f"ep {ep} task='{task[:40]}' frames {len(g)}")
    print("   MAE per joint     ", np.round(mae, 1))
    print("   GT   min lift/elbow/wristflex, max", np.round(g[:, 1].min(), 1), np.round(g[:, 2].max(), 1), np.round(g[:, 3].min(), 1))
    print("   PRED min lift/elbow/wristflex, max", np.round(p[:, 1].min(), 1), np.round(p[:, 2].max(), 1), np.round(p[:, 3].min(), 1))
    print("   gripper GT min/max", np.round(g[:, 5].min(), 1), np.round(g[:, 5].max(), 1), " PRED", np.round(p[:, 5].min(), 1), np.round(p[:, 5].max(), 1))
