"""Detect that a rollout has brought the arm back to its start pose, so the skill can end early.

ACT has no done signal, so a rollout runs for the skill's whole duration_s. Every demo starts and
ends at the rest pose, so a policy that finished its task drives the arm home and holds it there.
HomeWatch follows the joint positions (lerobot's /observation/state, the first five joints; the
gripper is left out because its rest opening varies) and fires once the arm has first moved well
away from the start pose and then stayed close to it for hold_s.

Thresholds are joint units as recorded by lerobot (degrees for these SO-101 datasets). Demo
measurements behind them: the arm moves 75-160 away from the start pose (max over joints) and ends
within 2-17 of it.
"""

from __future__ import annotations

from collections.abc import Sequence

LEAVE = 40.0  # max joint distance from the start pose that counts as having left home
TOLERANCE = 15.0  # max joint distance from the start pose that counts as home again
HOLD_S = 0.7  # how long the arm must stay home before the skill ends
MIN_ELAPSED_S = 4.0  # never end earlier than this after the first state
JOINTS = 5


class HomeWatch:
    def __init__(self, leave: float = LEAVE, tolerance: float = TOLERANCE, hold_s: float = HOLD_S,
                 min_elapsed_s: float = MIN_ELAPSED_S, joints: int = JOINTS) -> None:
        self.leave = leave
        self.tolerance = tolerance
        self.hold_s = hold_s
        self.min_elapsed_s = min_elapsed_s
        self.joints = joints
        self.start: list[float] | None = None
        self.t0: float | None = None
        self.left = False
        self.home_since: float | None = None
        self.fired = False

    def update(self, t: float, values: Sequence[float]) -> bool:
        """Feed one joint-position sample at time t (seconds); True once the arm is back home."""
        pose = [float(v) for v in values[: self.joints]]
        if self.start is None:
            self.start, self.t0 = pose, t
            return False
        distance = max(abs(a - b) for a, b in zip(pose, self.start))
        if distance > self.leave:
            self.left = True
        if not self.left or distance > self.tolerance:
            self.home_since = None
            return False
        if self.home_since is None:
            self.home_since = t
        assert self.t0 is not None
        if t - self.home_since >= self.hold_s and t - self.t0 >= self.min_elapsed_s:
            self.fired = True
        return self.fired
