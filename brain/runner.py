"""Skill runners: execute one skill on the arm (or pretend to).

A runner blocks in run() until the skill ends, the cancel event is set, or it fails.
While a runner is active it may hold the cameras (holds_cameras), so perception
must not open them until run() returns.
"""

from __future__ import annotations

import threading
import time
from dataclasses import dataclass
from typing import Protocol

from brain.registry import Skill


@dataclass
class RunResult:
    ok: bool
    duration_s: float
    error: str | None = None
    cancelled: bool = False
    # Path of the dataset recorded during the rollout, if the runner records one.
    dataset_root: str | None = None


class SkillRunner(Protocol):
    holds_cameras: bool

    def run(self, skill: Skill, cancel: threading.Event) -> RunResult: ...


class MockRunner:
    """Waits the skill's duration (scaled by speed) instead of moving an arm."""

    holds_cameras = False

    def __init__(self, speed: float = 1.0, fail_skills: set[str] | None = None) -> None:
        self.speed = speed
        self.fail_skills = set(fail_skills or ())

    def run(self, skill: Skill, cancel: threading.Event) -> RunResult:
        t0 = time.monotonic()
        total = skill.duration_s / self.speed
        while time.monotonic() - t0 < total:
            if cancel.wait(0.05):
                return RunResult(ok=False, duration_s=time.monotonic() - t0, cancelled=True)
        if skill.id in self.fail_skills:
            return RunResult(ok=False, duration_s=time.monotonic() - t0, error="injected failure")
        return RunResult(ok=True, duration_s=time.monotonic() - t0)
