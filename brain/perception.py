"""Perception interface: answers questions about the static (top) camera view.

Perception never drives the arm. look() returns a dict with at least
  answer: str, visible_objects: list[str]
and check() returns {"success": bool, "reason": str}.
"""

from __future__ import annotations

from typing import Any, Protocol


class Perception(Protocol):
    def look(self, question: str) -> dict[str, Any]: ...

    def check(self, question: str) -> dict[str, Any]: ...


class MockPerception:
    """Scripted answers: check() pops from check_results (default success)."""

    def __init__(self, objects: list[str] | None = None, check_results: list[bool] | None = None) -> None:
        self.objects = objects or ["reindeer", "snowman", "santa", "box"]
        self.check_results = list(check_results or [])

    def look(self, question: str) -> dict[str, Any]:
        return {"answer": f"(mock) I see: {', '.join(self.objects)}", "visible_objects": list(self.objects)}

    def check(self, question: str) -> dict[str, Any]:
        ok = self.check_results.pop(0) if self.check_results else True
        return {"success": ok, "reason": f"(mock) {question} -> {'yes' if ok else 'no'}"}
