# SO-101 cube-stacking robot test plan

**Start with configuration A, the 50,000-step Diffusion Policy with action overlap in the launcher.** The replay showed smaller arm jumps at replanning and identical gripper commands compared with the original 50,000-step rollout.

| Configuration | Checkpoint on this drive | How to run |
| --- | --- | --- |
| **A · Priority** | `model/050000/pretrained_model` | `just rollout-diffusion-blended` |
| B · Experimental continuity fine-tuning | `model/055000/pretrained_model` | `just rollout-interactive` |

Configuration B adds 5,000 training steps to the 50,000-step checkpoint. Both configurations execute eight actions before replanning and use ten DDIM steps.

## Set up the robot PC

Copy the contents of the USB `mosaico` folder to a local directory. The commands below use `~/mosaico-diffusion-25k`, the path from the earlier export. Use the actual directory if you copied it elsewhere. Open the Mosaico repository on the robot PC and keep its existing `.env` for the follower port, follower ID and the wrist and top cameras.

Add this recipe to the robot PC's `justfile` if it is missing. It uses the same hardware values as the existing `rollout-interactive` recipe.

```just
rollout-diffusion-blended policy sentence:
    uv run python tools/rollout_diffusion_blended.py --strategy.type=base --interactive=true --inference.type=sync \
      --policy.path="{{policy}}" {{follower}} --robot.cameras="{{cams}}" --task="{{sentence}}" --display_data=true
```

```bash
bundle="$HOME/mosaico-diffusion-25k"
export PYTHONPATH="$bundle/runtime/linux-x86_64-py312${PYTHONPATH:+:$PYTHONPATH}"
export TORCH_HOME="$bundle/torch-cache"
export PYTHONDONTWRITEBYTECODE=1
install -m 0644 "$bundle/tools/rollout_diffusion_blended.py" tools/rollout_diffusion_blended.py
task="Stack the right cube then the left cube on the centre cube"
```

The included Diffusion dependencies target Linux x86-64 with Python 3.12 and LeRobot 0.7.0. See [README.md](README.md) for the environment check.

## Run the comparison

Start with A for the first placement. Launch each configuration in its own interactive session.

```bash
# A
just rollout-diffusion-blended "$bundle/model/050000/pretrained_model" "$task"

# B
just rollout-interactive "$bundle/model/055000/pretrained_model" "$task"
```

Enter `/start` for each attempt and `/stop` to end it. Use the same ten cube placements and the same starting arm pose for both configurations. Alternate the order across placements after the first pair. Count a first pickup when the gripper grasps and lifts the first cube clear of the surface on its first attempt. Record completed towers and any visible pauses or abrupt movements.

| Configuration | First pickups out of 10 | Complete towers out of 10 |
| --- | ---: | ---: |
| A · 50k with action overlap | | |
| B · 55k with continuity fine-tuning | | |

## Offline results from six held-out episodes

| Metric | A · 50k with action overlap | B · 55k with continuity fine-tuning |
| --- | ---: | ---: |
| Arm command jump at replanning, p95 | **14.71** | 18.06 |
| All-motor MAE | 3.47 | **3.26** |
| Gripper MAE | **3.78** | 4.10 |

Configuration B exceeded the offline thresholds of 16 units for the arm jump and a 5% increase in gripper MAE. Use the first-pickup count to choose which configuration to use on the robot.
