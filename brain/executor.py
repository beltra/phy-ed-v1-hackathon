"""Plan executor: runs a queue of skills without a human in the loop.

The voice agent hands over a plan once (run_plan). The executor runs each step,
checks the result with perception, retries up to the skill's retry budget, and
moves on. pause / resume / replace_next take effect at skill boundaries only:
how the SO-101 behaves when a policy is cut mid-motion with an object in the
gripper is not established, so the only mid-skill action is stop().
"""

from __future__ import annotations

import threading
import time
from dataclasses import dataclass, field
from typing import Any

from brain.events import EventBus
from brain.perception import Perception
from brain.registry import Skill
from brain.runner import SkillRunner


@dataclass
class _Current:
    skill: Skill
    attempt: int
    started: float


@dataclass
class PlanState:
    queue: list[str] = field(default_factory=list)
    done: list[str] = field(default_factory=list)
    failed: list[str] = field(default_factory=list)
    skipped: list[str] = field(default_factory=list)


class PlanExecutor:
    def __init__(
        self,
        skills: dict[str, Skill],
        runner: SkillRunner,
        perception: Perception,
        bus: EventBus,
    ) -> None:
        self.skills = skills
        self.runner = runner
        self.perception = perception
        self.bus = bus
        self._lock = threading.Lock()
        self._thread: threading.Thread | None = None
        self._cancel = threading.Event()
        self._unpaused = threading.Event()
        self._unpaused.set()
        self._state = PlanState()
        self._current: _Current | None = None
        self._paused_at_boundary = False

    # ---- control surface (thread-safe) ----

    @property
    def busy(self) -> bool:
        return self._thread is not None and self._thread.is_alive()

    def run_plan(self, step_ids: list[str]) -> dict[str, Any]:
        unknown = [s for s in step_ids if s not in self.skills]
        if unknown:
            return {"ok": False, "error": f"unknown skills: {unknown}", "known": sorted(self.skills)}
        if not step_ids:
            return {"ok": False, "error": "empty plan"}
        with self._lock:
            if self.busy:
                return {"ok": False, "error": "a plan is already running; use replace_next, pause or stop"}
            self._state = PlanState(queue=list(step_ids))
            self._cancel.clear()
            self._unpaused.set()
            self._thread = threading.Thread(target=self._run, name="plan-executor", daemon=True)
            self._thread.start()
        return {"ok": True, "started": list(step_ids)}

    def pause(self) -> dict[str, Any]:
        if not self.busy:
            return {"ok": False, "error": "nothing is running"}
        self._unpaused.clear()
        return {"ok": True, "note": "will hold after the current skill finishes"}

    def resume(self) -> dict[str, Any]:
        if not self.busy:
            return {"ok": False, "error": "nothing is running"}
        self._unpaused.set()
        return {"ok": True}

    def replace_next(self, step_id: str) -> dict[str, Any]:
        if step_id not in self.skills:
            return {"ok": False, "error": f"unknown skill {step_id!r}", "known": sorted(self.skills)}
        with self._lock:
            if not self.busy:
                return {"ok": False, "error": "nothing is running; use run_plan"}
            old = self._state.queue[0] if self._state.queue else None
            if old is None:
                self._state.queue.append(step_id)
            else:
                self._state.queue[0] = step_id
        self.bus.publish("step_replaced", old=old, new=step_id)
        return {"ok": True, "replaced": old, "with": step_id}

    def stop(self, reason: str = "operator") -> dict[str, Any]:
        was_busy = self.busy
        self._stop_reason = reason
        self._cancel.set()
        self._unpaused.set()
        if was_busy and self._thread is not None:
            self._thread.join(timeout=30)
        return {"ok": True, "was_running": was_busy, "reason": reason}

    def status(self) -> dict[str, Any]:
        with self._lock:
            cur = self._current
            st = self._state
            out: dict[str, Any] = {
                "state": "idle" if not self.busy else ("paused" if self._paused_at_boundary else "running"),
                "queue": list(st.queue),
                "done": list(st.done),
                "failed": list(st.failed),
                "skipped": list(st.skipped),
            }
            if cur is not None:
                elapsed = time.monotonic() - cur.started
                out["current"] = {
                    "skill": cur.skill.id,
                    "attempt": cur.attempt,
                    "elapsed_s": round(elapsed, 1),
                    "planned_s": cur.skill.duration_s,
                    # Time-based only: ACT emits no progress signal.
                    "progress": round(min(elapsed / cur.skill.duration_s, 1.0), 2),
                }
        return out

    @property
    def camera_free(self) -> bool:
        return self._current is None or not self.runner.holds_cameras

    # ---- worker ----

    def _next_step(self) -> str | None:
        with self._lock:
            return self._state.queue.pop(0) if self._state.queue else None

    def _wait_boundary(self) -> None:
        if not self._unpaused.is_set():
            with self._lock:
                self._paused_at_boundary = True
            self.bus.publish("paused", next=self._state.queue[0] if self._state.queue else None)
            self._unpaused.wait()
            with self._lock:
                self._paused_at_boundary = False
            if not self._cancel.is_set():
                self.bus.publish("resumed")

    def _run(self) -> None:
        self.bus.publish("plan_started", steps=list(self._state.queue))
        while True:
            self._wait_boundary()
            if self._cancel.is_set():
                self.bus.publish("plan_stopped", remaining=list(self._state.queue), by=getattr(self, "_stop_reason", "operator"))
                return
            step_id = self._next_step()
            if step_id is None:
                break
            skill = self.skills[step_id]
            with self._lock:
                failed_needs = [r for r in skill.requires if r in self._state.failed or r in self._state.skipped]
                if failed_needs:
                    self._state.skipped.append(skill.id)
            if failed_needs:
                self.bus.publish("step_skipped", skill=skill.id, reason=f"{', '.join(failed_needs)} failed earlier in this plan")
                continue
            if not self._run_step(skill):
                self.bus.publish("plan_stopped", remaining=list(self._state.queue), by=getattr(self, "_stop_reason", "operator"))
                return
        self.bus.publish(
            "plan_done", done=list(self._state.done), failed=list(self._state.failed), skipped=list(self._state.skipped)
        )

    def _start_frame(self, skill: Skill) -> bytes | None:
        """Frame before the skill moves anything, for checks that compare before and after.

        Taken before the runner starts, while the camera is still free."""
        snapshot = getattr(self.perception, "snapshot", None)
        if not skill.check_with_start or snapshot is None:
            return None
        try:
            return snapshot()
        except Exception as exc:  # a missing start frame degrades the check, it must not stop the plan
            self.bus.publish("start_frame_failed", skill=skill.id, error=repr(exc))
            return None

    def _run_step(self, skill: Skill) -> bool:
        """Run one skill with retries. Returns False only when the plan was cancelled."""
        for attempt in range(1, skill.retries + 2):
            # Announced before the start frame is taken: a replayed scene shows this skill's own start.
            self.bus.publish("step_starting", skill=skill.id, attempt=attempt)
            start_frame = self._start_frame(skill)
            with self._lock:
                self._current = _Current(skill=skill, attempt=attempt, started=time.monotonic())
            self.bus.publish("step_started", skill=skill.id, target=skill.target, attempt=attempt)
            result = self.runner.run(skill, self._cancel)
            with self._lock:
                self._current = None
            if result.cancelled or self._cancel.is_set():
                return False
            check: dict[str, Any] = {}
            if result.ok:
                check = self.perception.check(skill.check, start_frame) if start_frame else self.perception.check(skill.check)
                success = bool(check.get("success"))
                reason = check.get("reason", "")
            else:
                success, reason = False, f"runner error: {result.error}"
            self.bus.publish(
                "check_passed" if success else "check_failed",
                skill=skill.id,
                attempt=attempt,
                reason=reason,
                duration_s=round(result.duration_s, 1),
                dataset_root=result.dataset_root,
                frame_path=check.get("frame_path"),
                checkpoint=str(skill.checkpoint) if skill.checkpoint else None,
            )
            if success:
                with self._lock:
                    self._state.done.append(skill.id)
                return True
            if attempt <= skill.retries:
                self.bus.publish("retrying", skill=skill.id, next_attempt=attempt + 1)
        with self._lock:
            self._state.failed.append(skill.id)
        self.bus.publish("step_failed", skill=skill.id, attempts=skill.retries + 1)
        return True
