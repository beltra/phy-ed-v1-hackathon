"""Skill registry loaded from skills.yaml."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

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
