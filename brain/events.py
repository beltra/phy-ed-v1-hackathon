"""Event bus: every brain event goes to a JSONL log and to subscribers (voice, console).

Events with speak=True are the ones the voice agent must narrate; the rest are status.
"""

from __future__ import annotations

import json
import threading
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable

from brain.registry import REPO_ROOT

# Only outcomes: every spoken event costs one LLM reply in the voice agent. Starts, retries,
# pauses and replacements are either asked for by the agent itself or follow from an outcome
# (a failed check is always followed by its retry), so they stay off this list.
SPOKEN_KINDS = {
    "check_passed",
    "check_failed",
    "step_failed",
    "step_skipped",
    "plan_done",
    "plan_stopped",
}


@dataclass
class Event:
    kind: str
    data: dict[str, Any] = field(default_factory=dict)
    ts: float = field(default_factory=time.time)

    @property
    def speak(self) -> bool:
        return self.kind in SPOKEN_KINDS

    def text(self) -> str:
        parts = ", ".join(f"{k}={v}" for k, v in self.data.items())
        return f"[robot event] {self.kind}" + (f": {parts}" if parts else "")


class EventBus:
    def __init__(self, log_path: Path | None = None) -> None:
        if log_path is None:
            log_path = REPO_ROOT / "logs" / f"events_{time.strftime('%Y%m%d_%H%M%S')}.jsonl"
        log_path.parent.mkdir(parents=True, exist_ok=True)
        self.log_path = log_path
        self._lock = threading.Lock()
        self._subscribers: list[Callable[[Event], None]] = []
        self.history: list[Event] = []

    def subscribe(self, fn: Callable[[Event], None]) -> None:
        self._subscribers.append(fn)

    def publish(self, kind: str, *, transient: bool = False, **data: Any) -> Event:
        """Deliver an event to subscribers; a transient one is not logged and not kept in history.

        Transient events carry high-rate telemetry (a mic level) that a late subscriber has no
        use for and that would otherwise grow the log without bound.
        """
        event = Event(kind=kind, data=data)
        if not transient:
            with self._lock:
                self.history.append(event)
                with self.log_path.open("a") as f:
                    f.write(json.dumps({**asdict(event), "speak": event.speak}, default=str) + "\n")
        for fn in list(self._subscribers):
            try:
                fn(event)
            except Exception as exc:  # a broken subscriber must not stop the robot loop
                print(f"event subscriber failed: {exc!r}")
        return event
