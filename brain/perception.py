"""Perception interface: answers questions about the static (top) camera view.

Perception never drives the arm. look() returns a dict with at least
  answer: str, visible_objects: list[str]
and check() returns {"success": bool, "reason": str}.
"""

from __future__ import annotations

from typing import Any, Protocol


class Perception(Protocol):
    def look(self, question: str) -> dict[str, Any]: ...

    def check(self, question: str, start_frame: bytes | None = None) -> dict[str, Any]: ...


class MockPerception:
    """Scripted answers: check() pops from check_results (default success)."""

    def __init__(
        self,
        objects: list[str] | None = None,
        check_results: list[bool] | None = None,
        task_on_table: str = "toy_packing",
    ) -> None:
        self.objects = objects or ["reindeer", "snowman", "santa", "box"]
        self.check_results = list(check_results or [])
        self.task_on_table = task_on_table

    def look(self, question: str) -> dict[str, Any]:
        return {
            "answer": f"(mock) I see: {', '.join(self.objects)}",
            "visible_objects": list(self.objects),
            "task_on_table": self.task_on_table,
            "tower_built": False,
        }

    def check(self, question: str, start_frame: bytes | None = None) -> dict[str, Any]:
        ok = self.check_results.pop(0) if self.check_results else True
        return {"success": ok, "reason": f"(mock) {question} -> {'yes' if ok else 'no'}"}
