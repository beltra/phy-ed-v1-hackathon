"""Feasibility check: is the target where the demos were, or somewhere the policy never saw?

Coverage is a sidecar file data/coverage/<dataset>.json written by scripts/build_coverage.py:
the start position of the target in the first top-camera frame of every demo, read from
Mosaico. Mosaico sequence metadata cannot be changed after ingest, hence the sidecar.

check() grabs a frame, locates the target and compares its position with the demo start
positions. All positions are normalized image coordinates (0-1, origin top-left). Distances
are in image-height units: x offsets are multiplied by IMAGE_ASPECT so a distance of 0.1
is the same number of pixels in both directions.

Verdict rule (distances to the nearest demo start, hull = convex hull of demo starts):
  familiar    nearest <= FAMILIAR_DISTANCE
  unfamiliar  outside the hull and nearest > EDGE_DISTANCE
  edge        everything else (inside the hull but in a gap, or just outside the hull)
  unknown     no coverage, no frame, or the target was not found

Cube skills (target "cubes"): every cube the detector finds is assessed against the pooled start
positions of all cubes in all demos, and the worst verdict is reported with one sentence plus
per-cube results under "cubes".

The thresholds are judgement calls from the spread of the 10 reindeer demos, not
calibrated against policy success.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Protocol

from brain.registry import REPO_ROOT

DEFAULT_COVERAGE_DIR = REPO_ROOT / "data" / "coverage"
IMAGE_ASPECT = 640 / 480
FAMILIAR_DISTANCE = 0.10
EDGE_DISTANCE = 0.18
# Offset beyond the demo bounding box before a position counts as "further <side>".
DIRECTION_MARGIN = 0.02


def coverage_path(dataset: str, coverage_dir: Path = DEFAULT_COVERAGE_DIR) -> Path:
    return Path(coverage_dir) / f"{dataset}.json"


def write_coverage(dataset: str, rows: list[dict[str, Any]], coverage_dir: Path = DEFAULT_COVERAGE_DIR) -> Path:
    path = coverage_path(dataset, coverage_dir)
    path.parent.mkdir(parents=True, exist_ok=True)
    clean = [
        {"sequence": r["sequence"], "x": round(float(r["x"]), 4), "y": round(float(r["y"]), 4),
         "confidence": round(float(r.get("confidence", 0.0)), 3)}
        for r in rows
    ]
    path.write_text(json.dumps(clean, indent=2) + "\n")
    return path


def read_coverage(dataset: str, coverage_dir: Path = DEFAULT_COVERAGE_DIR) -> list[dict[str, Any]]:
    """Demo start positions; [] when the file is missing or unreadable."""
    path = coverage_path(dataset, coverage_dir)
    try:
        rows = json.loads(path.read_text())
    except (OSError, ValueError):
        return []
    if not isinstance(rows, list):
        return []
    return [r for r in rows if isinstance(r, dict) and {"sequence", "x", "y"} <= r.keys()]


# -- geometry ---------------------------------------------------------------


def _scaled(p: tuple[float, float]) -> tuple[float, float]:
    return (p[0] * IMAGE_ASPECT, p[1])


def distance(a: tuple[float, float], b: tuple[float, float]) -> float:
    (ax, ay), (bx, by) = _scaled(a), _scaled(b)
    return math.hypot(ax - bx, ay - by)


def convex_hull(points: list[tuple[float, float]]) -> list[tuple[float, float]]:
    """Monotone chain; counter-clockwise, no repeated end point. Degenerate input returns what it has."""
    pts = sorted(set(points))
    if len(pts) <= 2:
        return pts

    def cross(o, a, b):
        return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])

    lower: list[tuple[float, float]] = []
    for p in pts:
        while len(lower) >= 2 and cross(lower[-2], lower[-1], p) <= 0:
            lower.pop()
        lower.append(p)
    upper: list[tuple[float, float]] = []
    for p in reversed(pts):
        while len(upper) >= 2 and cross(upper[-2], upper[-1], p) <= 0:
            upper.pop()
        upper.append(p)
    return lower[:-1] + upper[:-1]


def _segment_distance(p, a, b) -> float:
    (px, py), (ax, ay), (bx, by) = _scaled(p), _scaled(a), _scaled(b)
    dx, dy = bx - ax, by - ay
    length_sq = dx * dx + dy * dy
    t = 0.0 if length_sq == 0 else max(0.0, min(1.0, ((px - ax) * dx + (py - ay) * dy) / length_sq))
    return math.hypot(px - (ax + t * dx), py - (ay + t * dy))


def inside_hull(point: tuple[float, float], hull: list[tuple[float, float]], tolerance: float = 1e-9) -> bool:
    """Point in convex polygon (boundary counts). Hulls with fewer than 3 vertices are never inside
    unless the point lies on them."""
    if not hull:
        return False
    if len(hull) < 3:
        return any(_segment_distance(point, hull[i], hull[(i + 1) % len(hull)]) <= tolerance for i in range(len(hull)))
    for i in range(len(hull)):
        a, b = hull[i], hull[(i + 1) % len(hull)]
        if (b[0] - a[0]) * (point[1] - a[1]) - (b[1] - a[1]) * (point[0] - a[0]) < -tolerance:
            return False
    return True


def direction_words(point: tuple[float, float], demos: list[tuple[float, float]]) -> str:
    """Where the point lies relative to the demo bounding box, in plain words.

    Left, right, up and down are as seen in the top camera image.
    """
    xs = [d[0] for d in demos]
    ys = [d[1] for d in demos]
    parts = []
    if point[0] < min(xs) - DIRECTION_MARGIN:
        parts.append("left")
    elif point[0] > max(xs) + DIRECTION_MARGIN:
        parts.append("right")
    if point[1] < min(ys) - DIRECTION_MARGIN:
        parts.append("up")
    elif point[1] > max(ys) + DIRECTION_MARGIN:
        parts.append("down")
    if not parts:
        return "within the area the demos covered"
    return "further " + " and ".join(parts) + " than any demo"


def assess(point: tuple[float, float], demos: list[tuple[float, float]]) -> dict[str, Any]:
    """Pure geometry: verdict, nearest distance, hull membership and direction."""
    nearest = min(distance(point, d) for d in demos)
    hull = convex_hull(demos)
    inside = inside_hull(point, hull)
    if nearest <= FAMILIAR_DISTANCE:
        verdict = "familiar"
    elif not inside and nearest > EDGE_DISTANCE:
        verdict = "unfamiliar"
    else:
        verdict = "edge"
    return {
        "verdict": verdict,
        "nearest_demo_distance": round(nearest, 3),
        "inside_demo_area": inside,
        "direction": direction_words(point, demos),
    }


def summary_sentence(target: str, verdict: str, direction: str, nearest: float, demo_count: int) -> str:
    if verdict == "familiar":
        return f"The {target} is close to where I practised: {demo_count} demos, the nearest one very near."
    where = direction if direction.startswith("further") else "in a gap between my demos"
    if verdict == "edge":
        return f"The {target} is {where}, at the edge of what I have seen in {demo_count} demos. I can try, but it may be harder."
    return f"The {target} is {where}. I may not manage, but I can try."


CUBE_TARGETS = ("cubes", "cube")
_VERDICT_RANK = {"familiar": 0, "edge": 1, "unfamiliar": 2}
_NUMBER_WORDS = {1: "One", 2: "Two", 3: "Three", 4: "Four", 5: "Five", 6: "Six", 7: "Seven", 8: "Eight"}


def cubes_summary(cubes: list[dict[str, Any]], verdict: str, demo_count: int) -> str:
    total = len(cubes)
    if verdict == "familiar":
        which = "The cube is" if total == 1 else f"All {total} cubes are"
        return f"{which} close to where I practised: {demo_count} demos, the nearest ones very near."
    worst = [c for c in cubes if c["verdict"] == verdict]
    n = len(worst)
    subject = "One cube is" if n == 1 else f"{_NUMBER_WORDS.get(n, str(n))} of the {total} cubes are"
    if n == 1:
        direction = worst[0]["direction"]
        where = (direction.replace("than any demo", f"than any of my {demo_count} demos")
                 if direction.startswith("further")
                 else "in a gap between my demos" if verdict == "edge" else "away from where my demos started")
    else:
        where = f"away from where my {demo_count} demos started"
    if verdict == "edge":
        return f"{subject} {where}, at the edge of what I have seen. I can try, but it may be harder."
    return f"{subject} {where}. I may not manage, but I can try."


# -- checker ----------------------------------------------------------------


class _Locator(Protocol):
    def locate(self, jpeg: bytes, target: str) -> dict | None: ...


class FeasibilityChecker:
    """frames: any object with grab() -> bytes and last_path. detector: brain.detector.Detector.

    cube_detector: object with locate_all(jpeg) -> list of points, used for skills whose target is
    "cubes". Without it, `detector` is used if it has locate_all, otherwise the single-point path.
    """

    def __init__(self, frames: Any, detector: _Locator, coverage_dir: Path | str = DEFAULT_COVERAGE_DIR,
                 cube_detector: Any = None) -> None:
        self.frames = frames
        self.detector = detector
        self.cube_detector = cube_detector
        self.coverage_dir = Path(coverage_dir)

    def coverage(self, skill: Any) -> dict[str, Any]:
        target = getattr(skill, "target", None)
        rows = read_coverage(skill.dataset, self.coverage_dir)
        positions = [{"x": r["x"], "y": r["y"], "sequence": r["sequence"]} for r in rows]
        base = {"skill": skill.id, "target": target, "demo_positions": positions}
        if not positions:
            return {"ok": False, "error": f"no coverage file for {skill.dataset} (run scripts/build_coverage.py)", **base}
        return {"ok": True, **base}

    def check(self, skill: Any) -> dict[str, Any]:
        cov = self.coverage(skill)
        target = cov["target"]
        out: dict[str, Any] = {
            "ok": True, "skill": skill.id, "target": target, "verdict": "unknown", "position": None,
            "nearest_demo_distance": None, "inside_demo_area": None, "direction": None,
            "demo_count": len(cov["demo_positions"]), "summary": "", "frame_path": None,
        }
        if not target:
            out["summary"] = f"{skill.id} has no target object, so I cannot judge where it is."
            return out
        if not cov["ok"]:
            out["summary"] = f"I have no start positions from my demos of {skill.id}, so I cannot judge."
            return out
        try:
            jpeg = self.frames.grab()
        except Exception as exc:
            out.update(ok=False, error=f"camera: {type(exc).__name__}: {exc}",
                       summary="I could not get a camera frame to look for the target.")
            return out
        last = getattr(self.frames, "last_path", None)
        out["frame_path"] = str(last) if last else None
        if str(target).lower() in CUBE_TARGETS:
            multi = self.cube_detector or (self.detector if hasattr(self.detector, "locate_all") else None)
            if multi is not None:
                return self._check_cubes(out, cov, jpeg, multi)
        try:
            found = self.detector.locate(jpeg, target)
        except Exception as exc:
            out.update(ok=False, error=f"detector: {type(exc).__name__}: {exc}",
                       summary=f"I could not look for the {target} in the camera image.")
            return out
        if not found:
            out["summary"] = f"I cannot see the {target} in the camera image, so I cannot judge where it is."
            return out
        point = (float(found["x"]), float(found["y"]))
        demos = [(p["x"], p["y"]) for p in cov["demo_positions"]]
        result = assess(point, demos)
        out.update(
            position={"x": round(point[0], 4), "y": round(point[1], 4)},
            summary=summary_sentence(target, result["verdict"], result["direction"],
                                     result["nearest_demo_distance"], len(demos)),
            **result,
        )
        return out

    def _check_cubes(self, out: dict[str, Any], cov: dict[str, Any], jpeg: bytes, detector: Any) -> dict[str, Any]:
        try:
            points = detector.locate_all(jpeg)
        except Exception as exc:
            out.update(ok=False, error=f"detector: {type(exc).__name__}: {exc}",
                       summary="I could not look for the cubes in the camera image.")
            return out
        demos = [(p["x"], p["y"]) for p in cov["demo_positions"]]
        demo_count = len({p["sequence"] for p in cov["demo_positions"]})
        out["demo_count"] = demo_count
        out["cubes"] = []
        if not points:
            out["summary"] = "I cannot see any cube in the camera image, so I cannot judge where they are."
            return out
        cubes = []
        for found in points:
            point = (float(found["x"]), float(found["y"]))
            cubes.append({"position": {"x": round(point[0], 4), "y": round(point[1], 4)}, **assess(point, demos)})
        worst = max(cubes, key=lambda c: (_VERDICT_RANK[c["verdict"]], c["nearest_demo_distance"]))
        out.update(
            cubes=cubes,
            cube_count=len(cubes),
            position=worst["position"],
            verdict=worst["verdict"],
            nearest_demo_distance=worst["nearest_demo_distance"],
            inside_demo_area=worst["inside_demo_area"],
            direction=worst["direction"],
            summary=cubes_summary(cubes, worst["verdict"], demo_count),
        )
        return out
