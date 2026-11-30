"""Mosaico-backed answers for the voice agent's `query_mosaico` tool.

Two kinds of sequences matter, both named `<team>_...`:
  - demos: `<skill.dataset>_episode_NNNNNN`, ingested from teleoperated recordings;
  - rollouts ("evals"): ingested by `ingest_rollout`, carrying the metadata
    {"eval": true, "skill": id, "success": bool, "checkpoint": str, "recorded_at": iso, "attempt": int}.

Sequence metadata cannot be changed after ingest, so a rollout's outcome is fixed at ingest time.
The SDK has no aggregation: every figure here is computed client-side from per-sequence
metadata, and nothing is returned that was not read from Mosaico.
"""

from __future__ import annotations

import json
import os
import re
import statistics
import subprocess
import threading
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

from brain.registry import Skill

DEFAULT_TEAM = "claudeo_bisio"
EPISODE_RE = re.compile(r"^(?P<base>.+)_episode_(?P<idx>\d{6})$")
DEFAULT_PREP_DIR = Path(__file__).resolve().parent.parent


@dataclass(frozen=True)
class SequenceInfo:
    name: str
    duration_s: float
    frames: int | None
    tasks: tuple[str, ...]
    is_eval: bool
    skill: str | None
    success: bool | None
    checkpoint: str | None
    recorded_at: str | None
    attempt: int | None


def _info_from_handler(name: str, handler: Any) -> SequenceInfo:
    """Keep only the small fields needed; ingest also stores per-column stats that are large."""
    meta = handler.user_metadata or {}
    episode = (meta.get("_lerobot_") or {}).get("episode") or {}
    lo, hi = handler.timestamp_ns_min, handler.timestamp_ns_max
    duration = ((hi or 0) - (lo or 0)) / 1e9
    attempt = meta.get("attempt")
    return SequenceInfo(
        name=name,
        duration_s=duration,
        frames=episode.get("length"),
        tasks=tuple(episode.get("tasks") or ()),
        is_eval=meta.get("eval") is True,
        skill=meta.get("skill"),
        success=meta.get("success") if isinstance(meta.get("success"), bool) else None,
        checkpoint=meta.get("checkpoint"),
        recorded_at=meta.get("recorded_at"),
        attempt=int(attempt) if isinstance(attempt, (int, float)) else None,
    )


def _spread(values: list[float]) -> dict[str, float | None]:
    if not values:
        return {"median_s": None, "mean_s": None, "min_s": None, "max_s": None, "stdev_s": None, "cv": None}
    mean = statistics.fmean(values)
    stdev = statistics.pstdev(values) if len(values) > 1 else 0.0
    return {
        "median_s": round(statistics.median(values), 2),
        "mean_s": round(mean, 2),
        "min_s": round(min(values), 2),
        "max_s": round(max(values), 2),
        "stdev_s": round(stdev, 2),
        "cv": round(stdev / mean, 3) if mean > 0 and len(values) > 1 else None,
    }


def checkpoint_label(checkpoint: str | Path | None) -> str:
    """A checkpoint path as a shareable label: the run name, never an absolute or home path."""
    if not checkpoint:
        return "unknown"
    parts = Path(str(checkpoint)).parts
    if "train" in parts:
        i = len(parts) - 1 - parts[::-1].index("train")
        rest = [p for p in parts[i + 1 :] if p not in ("pretrained_model",)]
        if rest:
            return "/".join(rest)
    return Path(str(checkpoint)).name


class MosaicoQueries:
    """Implements the `MosaicoQueries` protocol of brain/tools.py.

    client_factory: callable returning a connected client; injectable for tests.
    cache_ttl_s: how long the sequence-name listings are reused. Per-sequence records are
        immutable after ingest and are kept for the life of the object.
    """

    def __init__(
        self,
        host: str | None = None,
        port: int | None = None,
        team: str | None = None,
        cache_ttl_s: float = 15.0,
        client_factory: Callable[[], Any] | None = None,
        prep_dir: Path | str | None = None,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.host = host or os.environ.get("MOSAICO_HOST", "localhost")
        self.port = int(port or os.environ.get("MOSAICO_PORT", "6726"))
        self.team = team or os.environ.get("TEAM", DEFAULT_TEAM)
        self.cache_ttl_s = cache_ttl_s
        self.prep_dir = Path(prep_dir or os.environ.get("MOSAICO_PREP_DIR", DEFAULT_PREP_DIR)).expanduser()
        self._client_factory = client_factory or self._connect
        self._clock = clock
        self._client: Any = None
        self._lock = threading.RLock()
        self._records: dict[str, SequenceInfo] = {}
        self._names: tuple[float, list[str]] | None = None
        self._eval_names: tuple[float, list[str]] | None = None

    # -- connection and cache ------------------------------------------------

    def _connect(self) -> Any:
        from mosaicolabs import MosaicoClient

        # The organisers' server may require a key; an empty or missing key connects without one.
        return MosaicoClient.connect(host=self.host, port=self.port, api_key=os.environ.get("MOSAICO_API_KEY") or None)

    def close(self) -> None:
        with self._lock:
            if self._client is not None:
                try:
                    self._client.close()
                except Exception:
                    pass
                self._client = None

    def clear_cache(self) -> None:
        with self._lock:
            self._names = None
            self._eval_names = None

    def _get_client(self) -> Any:
        if self._client is None:
            self._client = self._client_factory()
        return self._client

    def _fresh(self, entry: tuple[float, list[str]] | None) -> bool:
        return entry is not None and self._clock() - entry[0] < self.cache_ttl_s

    def _all_names(self) -> list[str]:
        if not self._fresh(self._names):
            names = [n for n in self._get_client().list_sequences() if n.startswith(self.team + "_")]
            self._names = (self._clock(), names)
        return self._names[1]

    def _eval_sequence_names(self) -> list[str]:
        if not self._fresh(self._eval_names):
            from mosaicolabs.query import QuerySequence

            resp = self._get_client().query(QuerySequence().with_user_metadata("eval", eq=True))
            names = [] if resp is None else [item.sequence.name for item in resp.items]
            self._eval_names = (self._clock(), [n for n in names if n.startswith(self.team + "_")])
        return self._eval_names[1]

    def _record(self, name: str) -> SequenceInfo | None:
        info = self._records.get(name)
        if info is None:
            handler = self._get_client().sequence_handler(name)
            if handler is None:
                return None
            info = _info_from_handler(name, handler)
            self._records[name] = info
        return info

    def _demo_names(self, skill: Skill) -> list[str]:
        """Demo sequence names from the name listing alone (one call): eval runs are named
        <team>_eval_..., so they never match a demo dataset's base name."""
        out = []
        for name in self._all_names():
            m = EPISODE_RE.match(name)
            if m and m.group("base") == skill.dataset and skill.uses_episode(int(m.group("idx"))):
                out.append(name)
        return sorted(out)

    # Reading one sequence's metadata through the event tunnel takes about 1 s, so a query reads at
    # most this many uncached demos and answers from the rest of the cache; warm_records() fills
    # the cache in the background after startup.
    MAX_UNCACHED_READS = 5

    def _demos(self, skill: Skill) -> list[SequenceInfo]:
        infos = []
        reads = 0
        for name in self._demo_names(skill):
            if name not in self._records:
                if reads >= self.MAX_UNCACHED_READS:
                    continue
                reads += 1
            info = self._record(name)
            if info is not None and not info.is_eval:
                infos.append(info)
        return sorted(infos, key=lambda i: i.name)

    def warm_records(self, skills: list[Skill]) -> None:
        """Read every demo's metadata, one sequence per lock hold, so queries interleave."""
        for skill in skills:
            try:
                with self._lock:
                    names = self._demo_names(skill)
                for name in names:
                    with self._lock:
                        self._record(name)
                    time.sleep(0.05)  # threading.Lock is not fair: let a waiting query take it
            except Exception:
                continue

    def _evals(self, skill_id: str) -> list[SequenceInfo]:
        infos = []
        for name in self._eval_sequence_names():
            info = self._record(name)
            if info is not None and info.is_eval and info.skill == skill_id:
                infos.append(info)
        return sorted(infos, key=lambda i: (i.recorded_at or "", i.name))

    # -- public entry point --------------------------------------------------

    def run(self, query: str, skill: Skill | None) -> dict[str, Any]:
        start = time.perf_counter()
        handlers = {
            "overview": self._overview,
            "demo_count": self._demo_count,
            "typical_duration": self._typical_duration,
            "last_run": self._last_run,
            "success_rate": self._success_rate,
            "difficulty": self._difficulty,
        }
        base = {"query": query, "skill": skill.id if skill else None, "source": "mosaico"}
        if query not in handlers:
            return {**base, "ok": False, "error": f"unknown query {query!r}", "known": sorted(handlers)}
        if query != "overview" and skill is None:
            return {**base, "ok": False, "error": f"query {query!r} needs a skill"}
        try:
            with self._lock:
                try:
                    result = handlers[query](skill)
                except Exception:
                    # A dropped connection leaves a dead client; reconnect once.
                    self.close()
                    self.clear_cache()
                    result = handlers[query](skill)
            out = {**base, "ok": True, **result}
        except Exception as exc:
            out = {**base, "ok": False, "error": f"Mosaico unreachable or failed: {type(exc).__name__}: {exc}"}
        out["latency_ms"] = round((time.perf_counter() - start) * 1000, 1)
        return out

    # -- queries ---------------------------------------------------------------

    def _overview(self, skill: Skill | None) -> dict[str, Any]:
        # Counts from the name listing only: reading every sequence's metadata through the event
        # tunnel takes minutes with hundreds of sequences.
        counts: dict[str, int] = {}
        evals = 0
        for name in self._all_names():
            if name.startswith(self.team + "_eval_"):
                evals += 1
                continue
            m = EPISODE_RE.match(name)
            base = m.group("base") if m else name
            counts[base] = counts.get(base, 0) + 1
        rows = [{"dataset": base, "demos": n} for base, n in sorted(counts.items())]
        return {"datasets": rows, "total_demos": sum(counts.values()), "eval_runs": evals}

    def _overview_with_minutes(self, skill: Skill | None) -> dict[str, Any]:
        groups: dict[str, list[SequenceInfo]] = {}
        evals = 0
        for name in self._all_names():
            m = EPISODE_RE.match(name)
            info = self._record(name)
            if info is None:
                continue
            if info.is_eval:
                evals += 1
                continue
            groups.setdefault(m.group("base") if m else name, []).append(info)
        rows = [
            {
                "dataset": base,
                "demos": len(items),
                "total_minutes": round(sum(i.duration_s for i in items) / 60, 2),
            }
            for base, items in sorted(groups.items())
        ]
        return {
            "datasets": rows,
            "total_demos": sum(r["demos"] for r in rows),
            "total_minutes": round(sum(r["total_minutes"] for r in rows), 2),
            "eval_runs": evals,
        }

    def _demo_count(self, skill: Skill) -> dict[str, Any]:
        demos = self._demo_names(skill)
        return {"dataset": skill.dataset, "demo_count": len(demos), "summary": f"{len(demos)} demos for {skill.id}"}

    def _typical_duration(self, skill: Skill) -> dict[str, Any]:
        demos = self._demos(skill)
        if not demos:
            return {"dataset": skill.dataset, "demo_count": 0, "summary": f"no demos for {skill.id}"}
        spread = _spread([d.duration_s for d in demos])
        total = len(self._demo_names(skill))
        return {
            "dataset": skill.dataset,
            "demo_count": len(demos),
            **({"demos_in_mosaico": total} if total != len(demos) else {}),
            **spread,
            "summary": f"demos of {skill.id} take a median {spread['median_s']} s "
            f"(range {spread['min_s']} to {spread['max_s']} s, {len(demos)} demos)",
        }

    def _last_run(self, skill: Skill) -> dict[str, Any]:
        runs = self._evals(skill.id)
        if not runs:
            return {"eval_runs": 0, "summary": f"no eval runs yet for {skill.id}"}
        last = runs[-1]
        return {
            "eval_runs": len(runs),
            "last_run": {
                "sequence": last.name,
                "success": last.success,
                "duration_s": round(last.duration_s, 2),
                "recorded_at": last.recorded_at,
                "checkpoint": last.checkpoint,
                "attempt": last.attempt,
            },
            "summary": f"last run of {skill.id}: {'success' if last.success else 'failure'}, "
            f"{round(last.duration_s, 1)} s, recorded {last.recorded_at}",
        }

    def _success_rate(self, skill: Skill) -> dict[str, Any]:
        runs = [r for r in self._evals(skill.id) if r.success is not None]
        if not runs:
            return {"eval_runs": 0, "summary": f"no eval runs yet for {skill.id}"}
        by_ckpt: dict[str, list[bool]] = {}
        for r in runs:
            by_ckpt.setdefault(r.checkpoint or "unknown", []).append(bool(r.success))
        k = sum(1 for r in runs if r.success)
        return {
            "eval_runs": len(runs),
            "successes": k,
            "success_rate": round(k / len(runs), 3),
            "per_checkpoint": {
                c: {"successes": sum(v), "runs": len(v), "success_rate": round(sum(v) / len(v), 3)}
                for c, v in sorted(by_ckpt.items())
            },
            "summary": f"{k} of {len(runs)} eval runs of {skill.id} succeeded",
        }

    def _difficulty(self, skill: Skill) -> dict[str, Any]:
        return difficulty_from_evidence(
            skill.id,
            demo_durations=[d.duration_s for d in self._demos(skill)],
            eval_successes=[r.success for r in self._evals(skill.id) if r.success is not None],
            eval_attempts=[r.attempt for r in self._evals(skill.id) if r.attempt is not None],
        )

    # -- ingest ----------------------------------------------------------------

    def ingest_rollout(
        self,
        dataset_root: str | Path,
        skill: str,
        success: bool,
        checkpoint: str | Path,
        attempt: int = 1,
        name_tag: str = "",
        extra_metadata: dict[str, Any] | None = None,
        timeout_s: float = 300.0,
    ) -> dict[str, Any]:
        """Validate then ingest a rollout dataset as `<team>_eval_<skill>_<timestamp>`.

        The metadata holds the outcome (it cannot be edited later) and nothing private:
        the checkpoint is reduced to a run-name label. name_tag is inserted after `eval_`
        (e.g. "test"); extra_metadata is merged last and must be non-private too.
        """
        root = Path(dataset_root).expanduser()
        now = datetime.now(timezone.utc)
        tag = f"{name_tag}_" if name_tag else ""
        name = f"{self.team}_eval_{tag}{skill}_{now.strftime('%Y%m%dT%H%M%S')}"
        metadata = {
            "team": self.team,
            "eval": True,
            "skill": skill,
            "success": bool(success),
            "checkpoint": checkpoint_label(checkpoint),
            "recorded_at": now.astimezone().isoformat(),
            "attempt": int(attempt),
            **(extra_metadata or {}),
        }
        # The mosaico CLI selects its server from MOSAICO_DAEMON_URL (then MOSAICO_PROFILE, then the
        # config file default), not from MOSAICO_HOST; without it ingest goes to the default profile.
        env = {
            **os.environ,
            "MOSAICO_HOST": self.host,
            "MOSAICO_PORT": str(self.port),
            "MOSAICO_DAEMON_URL": f"{self.host}:{self.port}",
        }
        uv = ["uv", "run", "--project", str(self.prep_dir)]
        try:
            check = subprocess.run(
                [*uv, "python", str(self.prep_dir / "tools/validate_dataset.py"), str(root)],
                capture_output=True, text=True, timeout=timeout_s, env=env, cwd=self.prep_dir,
            )
            if check.returncode != 0:
                return {"ok": False, "stage": "validate", "error": (check.stdout + check.stderr)[-600:]}
            inject = subprocess.run(
                [*uv, "mosaico", "inject", "lerobot", "--name", name, "--metadata", json.dumps(metadata), str(root)],
                capture_output=True, text=True, timeout=timeout_s, env=env, cwd=self.prep_dir,
            )
        except (subprocess.TimeoutExpired, OSError) as exc:
            return {"ok": False, "stage": "run", "error": f"{type(exc).__name__}: {exc}"}
        if inject.returncode != 0:
            return {"ok": False, "stage": "inject", "error": (inject.stdout + inject.stderr)[-600:]}
        self.clear_cache()
        return {"ok": True, "name": name, "metadata": metadata}


def difficulty_from_evidence(
    skill_id: str,
    demo_durations: list[float],
    eval_successes: list[bool],
    eval_attempts: list[int],
) -> dict[str, Any]:
    """Transparent difficulty score; every factor shows its evidence and points (0 easy to 2 hard).

    Factors present are averaged: below 0.75 easy, below 1.5 medium, otherwise hard.
    Factors without evidence are omitted, not guessed.
    """
    evidence: dict[str, Any] = {"demo_count": len(demo_durations), "eval_runs": len(eval_successes)}
    points: dict[str, int] = {}

    if eval_successes:
        rate = sum(eval_successes) / len(eval_successes)
        evidence["success_rate"] = round(rate, 3)
        points["success_rate"] = 0 if rate >= 0.8 else 1 if rate >= 0.5 else 2
    if len(demo_durations) >= 3:
        spread = _spread(demo_durations)
        evidence["duration_cv"] = spread["cv"]
        points["duration_cv"] = 0 if spread["cv"] < 0.15 else 1 if spread["cv"] < 0.30 else 2
    if demo_durations:
        points["demo_count"] = 0 if len(demo_durations) >= 30 else 1 if len(demo_durations) >= 15 else 2
    if eval_attempts:
        mean_attempt = statistics.fmean(eval_attempts)
        evidence["mean_attempts"] = round(mean_attempt, 2)
        points["retries"] = 0 if mean_attempt <= 1.0 else 1 if mean_attempt <= 1.5 else 2

    rule = (
        "points per factor, 0 easy to 2 hard: success_rate >=0.8:0, >=0.5:1, else 2; "
        "duration_cv (demos, needs 3+) <0.15:0, <0.30:1, else 2; demo_count >=30:0, >=15:1, else 2; "
        "retries (mean attempt per eval run) <=1.0:0, <=1.5:1, else 2. "
        "Label from the mean of the factors that have evidence: <0.75 easy, <1.5 medium, else hard."
    )
    notes = []
    if not eval_successes:
        notes.append("no eval runs yet")
    if not demo_durations:
        notes.append("no demos found")
    if not points:
        return {
            "label": None, "evidence": evidence, "points": points, "rule": rule, "notes": notes,
            "summary": f"not enough evidence to rate {skill_id}: " + ", ".join(notes),
        }
    score = statistics.fmean(points.values())
    label = "easy" if score < 0.75 else "medium" if score < 1.5 else "hard"
    return {
        "label": label,
        "score": round(score, 2),
        "evidence": evidence,
        "points": points,
        "rule": rule,
        "notes": notes,
        "confidence": "low" if not eval_successes else "normal",
        "summary": f"{skill_id} rated {label} (score {round(score, 2)} of 2) from "
        + ", ".join(f"{k}={v}" for k, v in evidence.items() if v is not None)
        + ("; " + ", ".join(notes) if notes else ""),
    }
