"""Run synchronous SO-101 Diffusion rollouts with overlapping action chunks."""

from copy import copy
from unittest.mock import patch

import torch
from lerobot.policies.diffusion import modeling_diffusion
from lerobot.policies.diffusion.configuration_diffusion import DiffusionConfig
from lerobot.utils.constants import ACTION
from torch import Tensor


PREVIOUS_WEIGHTS = (0.30, 0.15)
ARM_JOINTS = slice(0, 5)


class BlendedDiffusionPolicy(modeling_diffusion.DiffusionPolicy):
    """Blend the first two arm commands with the preceding plan at the same times."""

    def __init__(self, config: DiffusionConfig, **kwargs):
        overlap = len(PREVIOUS_WEIGHTS)
        action = config.output_features.get(ACTION)
        if action is None or tuple(action.shape) != (6,):
            raise ValueError("Expected SO-101 actions with five arm joints and the gripper last")
        if config.n_action_steps < overlap:
            raise ValueError("The execution chunk must contain at least two actions")
        if config.n_action_steps + overlap > config.horizon - config.n_obs_steps + 1:
            raise ValueError("The prediction horizon must cover the execution chunk and the two-action overlap")

        super().__init__(config, **kwargs)
        # The sampler exposes two extra commands from its existing trajectory.
        # The policy queue still executes exactly config.n_action_steps.
        sampling_config = copy(config)
        sampling_config.n_action_steps += overlap
        self.diffusion.config = sampling_config

    def reset(self) -> None:
        super().reset()
        self._previous_arm_tail: Tensor | None = None

    def drop_queued_actions(self) -> None:
        super().drop_queued_actions()
        self._previous_arm_tail = None

    @torch.no_grad()
    def predict_action_chunk(self, batch: dict[str, Tensor], *, noise: Tensor | None = None) -> Tensor:
        plan = super().predict_action_chunk(batch, noise=noise)
        steps = self.config.n_action_steps
        actions = plan[:, :steps]
        if self._previous_arm_tail is not None:
            for offset, weight in enumerate(PREVIOUS_WEIGHTS):
                actions[:, offset, ARM_JOINTS].lerp_(self._previous_arm_tail[:, offset], weight)
        self._previous_arm_tail = plan[:, steps:, ARM_JOINTS].clone()
        return actions


def main() -> None:
    from lerobot.configs import parser
    from lerobot.inference import SyncInferenceConfig
    from lerobot.robots.so_follower import SOFollowerRobotConfig
    from lerobot.rollout import RolloutConfig
    from lerobot.scripts.lerobot_rollout import rollout
    from lerobot.utils import register_third_party_plugins

    @parser.wrap()
    def rollout_blended(cfg: RolloutConfig) -> None:
        if cfg.policy is None or cfg.policy.type != "diffusion":
            raise ValueError("Pass a Diffusion checkpoint with --policy.path")
        if not isinstance(cfg.inference, SyncInferenceConfig) or cfg.use_torch_compile:
            raise ValueError("Action overlap requires --inference.type=sync and --use_torch_compile=false")
        if not isinstance(cfg.robot, SOFollowerRobotConfig):
            raise ValueError("Action overlap expects the SO-101 follower joint order")
        with patch.object(modeling_diffusion, "DiffusionPolicy", BlendedDiffusionPolicy):
            rollout(cfg)

    register_third_party_plugins()
    rollout_blended()


if __name__ == "__main__":
    main()
