# Mosaico cube stacking with Diffusion Policy

Start with **configuration A, the 50,000-step Diffusion Policy with action overlap in the launcher**. The [robot test plan](ROBOT_TEST_PLAN.md) contains the setup, both launch commands and the paired test procedure.

The 50k weights are in `model/050000/pretrained_model`, and the experimental continuity fine-tune is in `model/055000/pretrained_model`. The earlier checkpoint is in `model/025000/pretrained_model`.

## Training and evaluation

We trained on 87 of the 99 cube-stacking demonstrations. We set aside six episodes for validation and excluded six recordings with known issues. The policy uses the two most recent observations from the `wrist` and `top` cameras and the six motor positions. It uses a ResNet18 per camera and a temporal U-Net to predict an action sequence with a 32-step horizon. At inference it runs ten DDIM denoising steps and executes eight actions before replanning.

We evaluated the 25,000-step checkpoint offline on all six held-out episodes, covering 4,088 frames. The values below are mean absolute errors in the recorded motor-command units, averaged across episodes.

| Metric | MAE |
| --- | ---: |
| All six motors | **4.65** |
| First second of each episode | 5.27 |
| Gripper | 5.36 |
| Elbow | 5.43 |

These results describe how closely the predictions match recorded commands. Pickup and stacking success still need to be measured on the physical robot.

## Run on the robot PC

Copy the contents of this USB folder into `~/mosaico-diffusion-25k`. Open a terminal in the Mosaico repository you used for ACT, with its LeRobot 0.7.0 environment configured. The bundle includes Diffusers 0.39.0 and its additional dependencies for Linux x86-64 with Python 3.12, along with the ResNet18 weight cache.

```bash
bundle="$HOME/mosaico-diffusion-25k"
export PYTHONPATH="$bundle/runtime/linux-x86_64-py312${PYTHONPATH:+:$PYTHONPATH}"
export TORCH_HOME="$bundle/torch-cache"
export PYTHONDONTWRITEBYTECODE=1
uv run --no-sync python -c 'import diffusers, torch; from importlib.metadata import version; print(version("lerobot"), diffusers.__version__, torch.cuda.is_available())'
```

The environment check should print `0.7.0 0.39.0 True` on a CUDA-enabled PC. Use the robot PC's follower port, follower ID and camera indices in the repository's `.env`. Configure the wrist camera as `wrist` and the overhead camera as `top`. The policy expects 640 × 480 images from both cameras.

To verify the transfer, run `sha256sum -c SHA256SUMS` from the copied folder.
