"""The tool surface the voice agent (or the text console) calls.

TOOL_SPECS is the single source for tool names, descriptions and parameters; the
ElevenLabs agent definition and the console are both generated from it, so a
skill added to skills.yaml shows up everywhere as an enum value.
"""

from __future__ import annotations

from typing import Any, Callable, Protocol

from brain.events import EventBus
from brain.executor import PlanExecutor
from brain.perception import Perception
from brain.registry import Skill

MOSAICO_QUERIES = [
    "overview", "demo_count", "typical_duration", "last_run", "success_rate", "difficulty", "feasibility",
]


class MosaicoQueries(Protocol):
    def run(self, query: str, skill: Skill | None) -> dict[str, Any]: ...


class NoMosaico:
    def run(self, query: str, skill: Skill | None) -> dict[str, Any]:
        return {"available": False, "error": "Mosaico queries not connected"}


def tool_specs(skills: dict[str, Skill]) -> list[dict[str, Any]]:
    """JSON-schema tool specs. Parameter types stay within what ElevenLabs client tools accept."""
    skill_ids = sorted(skills)
    skill_param = {
        "type": "string",
        "enum": skill_ids,
        "description": "Skill id from list_skills. Map what the operator said (aliases) to one of these.",
    }
    return [
        {
            "name": "list_skills",
            "description": "List the skills the robot can run, their targets, aliases and whether each is trained.",
            "parameters": {"type": "object", "properties": {}, "required": []},
        },
        {
            "name": "look",
            "description": (
                "Look at the table through the static camera and answer a question "
                "(which objects are present, where they are, whether a step succeeded). "
                "Also returns task_on_table (which task the table is set up for, mixed or none) "
                "and tower_built (a standing cube tower is there); visible_objects lists \"rectangle\" only while "
                "the pegs rectangle is loose on the table. "
                "Unavailable while a skill is moving the arm."
            ),
            "parameters": {
                "type": "object",
                "properties": {"question": {"type": "string", "description": "What to find out from the image."}},
                "required": ["question"],
            },
        },
        {
            "name": "run_plan",
            "description": (
                "Start a plan: an ordered list of skills. Returns immediately; the robot runs every step on "
                "its own, checks each one with the camera and retries once. Progress arrives as "
                "[robot event] messages. Never ask the operator to confirm between steps."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "steps": {
                        "type": "array",
                        "items": skill_param,
                        "description": "Skill ids in execution order.",
                    }
                },
                "required": ["steps"],
            },
        },
        {
            "name": "replace_next",
            "description": "Replace the next queued step (for 'no, the other one' / 'do X first'). Applies at the next skill boundary.",
            "parameters": {"type": "object", "properties": {"step": skill_param}, "required": ["step"]},
        },
        {
            "name": "pause",
            "description": "Hold after the current skill finishes ('wait').",
            "parameters": {"type": "object", "properties": {}, "required": []},
        },
        {
            "name": "resume",
            "description": "Continue a paused plan.",
            "parameters": {"type": "object", "properties": {}, "required": []},
        },
        {
            "name": "stop",
            "description": "Stop now: the arm returns to its start pose and the plan ends.",
            "parameters": {"type": "object", "properties": {}, "required": []},
        },
        {
            "name": "status",
            "description": "Current plan state: running step, elapsed time, time-based progress, queue, done, failed.",
            "parameters": {"type": "object", "properties": {}, "required": []},
        },
        {
            "name": "query_mosaico",
            "description": (
                "Answer questions about the robot's own data in Mosaico: how many demos it learned a skill from, "
                "how long the skill usually takes, how the last run went, its success rate, how hard it is "
                "(with the evidence), and feasibility: whether the target now sits where the demos started "
                "(call it before run_plan; if the verdict is edge or unfamiliar, say so and still try). "
                "Answer only from what this returns."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string", "enum": MOSAICO_QUERIES},
                    "skill": {**skill_param, "description": "Skill id; omit for overview."},
                },
                "required": ["query"],
            },
        },
    ]


class Brain:
    def __init__(
        self,
        skills: dict[str, Skill],
        executor: PlanExecutor,
        perception: Perception,
        bus: EventBus,
        mosaico: MosaicoQueries | None = None,
        feasibility: Any = None,
    ) -> None:
        self.skills = skills
        self.executor = executor
        self.perception = perception
        self.bus = bus
        self.mosaico = mosaico or NoMosaico()
        # FeasibilityChecker: check(skill) -> dict, coverage(skill) -> dict; needs the camera.
        self.feasibility = feasibility
        self.handlers: dict[str, Callable[[dict[str, Any]], dict[str, Any]]] = {
            "list_skills": lambda p: self.list_skills(),
            "look": lambda p: self.look(p.get("question", "What is on the table?")),
            "run_plan": lambda p: self.executor.run_plan(list(p.get("steps") or [])),
            "replace_next": lambda p: self.executor.replace_next(p.get("step", "")),
            "pause": lambda p: self.executor.pause(),
            "resume": lambda p: self.executor.resume(),
            "stop": lambda p: self.executor.stop("voice"),
            "status": lambda p: self.executor.status(),
            "query_mosaico": lambda p: self.query_mosaico(p.get("query", "overview"), p.get("skill")),
        }

    def call(self, name: str, params: dict[str, Any] | None = None) -> dict[str, Any]:
        params = params or {}
        self.bus.publish("tool_call", tool=name, params=params)
        handler = self.handlers.get(name)
        if handler is None:
            result = {"ok": False, "error": f"unknown tool {name!r}"}
        else:
            try:
                result = handler(params)
            except Exception as exc:
                result = {"ok": False, "error": f"{type(exc).__name__}: {exc}"}
        self.bus.publish("tool_result", tool=name, result=result)
        return result

    def list_skills(self) -> dict[str, Any]:
        return {
            "skills": [
                {"id": s.id, "skill": s.skill, "target": s.target, "aliases": list(s.aliases), "trained": s.trained}
                for s in self.skills.values()
            ]
        }

    def look(self, question: str) -> dict[str, Any]:
        if not self.executor.camera_free:
            return {"ok": False, "error": "camera is in use by the running skill; ask again at the next step"}
        return {"ok": True, **self.perception.look(question)}

    def query_mosaico(self, query: str, skill_id: str | None) -> dict[str, Any]:
        if query not in MOSAICO_QUERIES:
            return {"ok": False, "error": f"unknown query {query!r}", "known": MOSAICO_QUERIES}
        skill = self.skills.get(skill_id) if skill_id else None
        if skill_id and skill is None:
            return {"ok": False, "error": f"unknown skill {skill_id!r}"}
        if query == "feasibility":
            if skill is None:
                return {"ok": False, "error": "feasibility needs a skill"}
            if self.feasibility is None:
                return {"ok": False, "error": "feasibility check not connected"}
            if not self.executor.camera_free:
                return {"ok": False, "error": "camera is in use by the running skill"}
            return self.feasibility.check(skill)
        return self.mosaico.run(query, skill)
