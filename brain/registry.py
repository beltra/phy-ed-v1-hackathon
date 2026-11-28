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
        )
    return skills


# A policy rollout gets the slowest demonstration's length plus this margin: ACT has no done
# signal, so the rollout ends on time, and cutting it shorter than a demo can stop it mid-place.
DURATION_MARGIN = 1.10
DURATION_MIN_S = 8.0
DURATION_MAX_S = 45.0


def duration_from_demos(max_demo_s: float) -> float:
    return float(min(max(math.ceil(max_demo_s * DURATION_MARGIN), DURATION_MIN_S), DURATION_MAX_S))


def with_demo_durations(skills: dict[str, Skill], mosaico: Any) -> dict[str, dict[str, Any]]:
    """Replace each skill's duration_s, in place, with one derived from its demos in Mosaico.

    `mosaico.run("typical_duration", skill)` must return max_s and demo_count. A skill with no
    demos, or a failed query, keeps its skills.yaml value. Returns {skill_id: {duration_s, source,
    ...}} for logging.
    """
    report: dict[str, dict[str, Any]] = {}
    for skill_id, skill in list(skills.items()):
        try:
            r = mosaico.run("typical_duration", skill)
        except Exception as exc:  # Mosaico unreachable must not stop the robot from starting
            r = {"ok": False, "error": repr(exc)}
        if r.get("demo_count") and r.get("max_s"):
            d = duration_from_demos(float(r["max_s"]))
            skills[skill_id] = replace(skill, duration_s=d, duration_source="mosaico")
            report[skill_id] = {"duration_s": d, "source": "mosaico", "max_demo_s": r["max_s"], "demos": r["demo_count"]}
        else:
            report[skill_id] = {"duration_s": skill.duration_s, "source": "skills.yaml", "reason": r.get("summary") or r.get("error")}
    return report
