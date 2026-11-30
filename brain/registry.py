"""Skill registry loaded from skills.yaml."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import math
from dataclasses import replace
from typing import Any

import yaml

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_REGISTRY = REPO_ROOT / "skills.yaml"


@dataclass(frozen=True)
class Skill:
    id: str
    skill: str
    target: str | None
    task: str
    checkpoint: Path | None
    dataset: str
    duration_s: float
    check: str
    retries: int
    aliases: tuple[str, ...] = field(default_factory=tuple)
    # Where duration_s came from: "skills.yaml", or "mosaico" when derived from the demos.
    duration_source: str = "skills.yaml"
    description: str = ""
    # The success check also gets the frame from just before the skill started.
    check_with_start: bool = False
    # Skill ids that must not have failed earlier in the same plan.
    requires: tuple[str, ...] = field(default_factory=tuple)
    mock_episode: int | None = None
    # (first, last, step) of the dataset episodes that are demos of this skill; None means all.
    episodes: tuple[int, int, int] | None = None
    # Extra lerobot-rollout arguments for this skill's policy (e.g. a SmolVLA camera rename_map).
    rollout_args: tuple[str, ...] = field(default_factory=tuple)

    def uses_episode(self, index: int) -> bool:
        if self.episodes is None:
            return True
        first, last, step = self.episodes
        return first <= index <= last and (index - first) % step == 0

    @property
    def trained(self) -> bool:
        return self.checkpoint is not None and self.checkpoint.exists()


def load_registry(path: Path = DEFAULT_REGISTRY) -> dict[str, Skill]:
    raw = yaml.safe_load(path.read_text())
    defaults = raw.get("defaults", {})
    skills: dict[str, Skill] = {}
    for skill_id, entry in raw["skills"].items():
        ckpt = entry.get("checkpoint")
        skills[skill_id] = Skill(
            id=skill_id,
            skill=entry["skill"],
            target=entry.get("target"),
            task=entry["task"],
            checkpoint=(REPO_ROOT / Path(ckpt).expanduser()) if ckpt else None,
            dataset=entry["dataset"],
            duration_s=float(entry["duration_s"]),
            check=entry["check"],
            retries=int(entry.get("retries", defaults.get("retries", 1))),
            aliases=tuple(entry.get("aliases", [])),
            description=entry.get("description") or f"runs {skill_id}",
            check_with_start=bool(entry.get("check_with_start", False)),
            requires=tuple(entry.get("requires", [])),
            mock_episode=entry.get("mock_episode"),
            rollout_args=tuple(str(a) for a in entry.get("rollout_args") or ()),
            episodes=_episode_range(entry.get("episodes")),
        )
    for s in skills.values():
        missing = [r for r in s.requires if r not in skills]
        if missing:
            raise ValueError(f"{s.id} requires unknown skills {missing}")
    return skills


def _episode_range(value: Any) -> tuple[int, int, int] | None:
    if value is None:
        return None
    return int(value["first"]), int(value["last"]), int(value.get("step", 1))


@dataclass(frozen=True)
class Task:
    """What the operator means by "do the task": an ordered plan of skills."""

    id: str
    description: str
    steps: tuple[str, ...]
    aliases: tuple[str, ...] = field(default_factory=tuple)


def load_tasks(path: Path = DEFAULT_REGISTRY, skills: dict[str, Skill] | None = None) -> dict[str, Task]:
    raw = yaml.safe_load(path.read_text())
    skills = skills if skills is not None else load_registry(path)
    tasks: dict[str, Task] = {}
    for task_id, entry in (raw.get("tasks") or {}).items():
        steps = tuple(entry["steps"])
        unknown = [s for s in steps if s not in skills]
        if unknown:
            raise ValueError(f"task {task_id} has unknown steps {unknown}")
        tasks[task_id] = Task(task_id, entry.get("description", ""), steps, tuple(entry.get("aliases", [])))
    return tasks


# A policy rollout gets the slowest demonstration's length plus this margin: ACT has no done
# signal, so the rollout ends on time, and cutting it shorter than a demo can stop it mid-place.
DURATION_MARGIN = 1.10
DURATION_MIN_S = 8.0
DURATION_MAX_S = 45.0


def duration_from_demos(max_demo_s: float) -> float:
    return float(min(max(math.ceil(max_demo_s * DURATION_MARGIN), DURATION_MIN_S), DURATION_MAX_S))


def with_demo_durations(skills: dict[str, Skill], mosaico: Any) -> dict[str, dict[str, Any]]:
    """Raise each skill's duration_s, in place, to the one derived from its demos in Mosaico.

    `mosaico.run("typical_duration", skill)` must return max_s and demo_count. The skills.yaml
    value is a floor: a rollout ends early once the arm is back home (brain.home_watch), so a
    longer timeout costs nothing on success, while a policy slower than its demos (the snowman
    dithers before grasping) needs the extra time. A skill with no demos, or a failed query,
    keeps its skills.yaml value. Returns {skill_id: {duration_s, source,
    ...}} for logging.
    """
    report: dict[str, dict[str, Any]] = {}
    for skill_id, skill in list(skills.items()):
        try:
            r = mosaico.run("typical_duration", skill)
        except Exception as exc:  # Mosaico unreachable must not stop the robot from starting
            r = {"ok": False, "error": repr(exc)}
        if r.get("demo_count") and r.get("max_s"):
            from_demos = duration_from_demos(float(r["max_s"]))
            d = max(from_demos, skill.duration_s)
            source = "mosaico" if from_demos >= skill.duration_s else "skills.yaml (above mosaico)"
            skills[skill_id] = replace(skill, duration_s=d, duration_source=source)
            report[skill_id] = {"duration_s": d, "source": source, "max_demo_s": r["max_s"], "demos": r["demo_count"]}
        else:
            report[skill_id] = {"duration_s": skill.duration_s, "source": "skills.yaml", "reason": r.get("summary") or r.get("error")}
    return report
