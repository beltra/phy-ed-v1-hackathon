"""Offline tests: geometry, verdicts and coverage file I/O. No Mosaico, no model."""

from pathlib import Path
from types import SimpleNamespace

import pytest

from brain import feasibility as fe

DEMOS = [(0.3, 0.3), (0.5, 0.3), (0.7, 0.3), (0.3, 0.7), (0.5, 0.7), (0.7, 0.7), (0.5, 0.5)]
SKILL = SimpleNamespace(id="pick_place_x", target="reindeer", dataset="ds")


class FakeFrames:
    last_path = Path("/tmp/frame.jpg")

    def grab(self) -> bytes:
        return b"jpeg"


class FakeDetector:
    def __init__(self, result):
        self.result = result

    def locate(self, jpeg, target):
        return self.result


def checker(tmp_path, result, rows=True):
    if rows:
        fe.write_coverage("ds", [{"sequence": f"ds_episode_{i:06d}", "x": x, "y": y, "confidence": 0.9}
                                 for i, (x, y) in enumerate(DEMOS)], tmp_path)
    return fe.FeasibilityChecker(FakeFrames(), FakeDetector(result), tmp_path)


def at(x, y):
    return {"x": x, "y": y, "bbox": [x - .01, y - .01, x + .01, y + .01], "confidence": 0.8}


def test_hull_contains_interior_and_rejects_exterior():
    hull = fe.convex_hull(DEMOS)
    assert len(hull) == 4
    assert fe.inside_hull((0.4, 0.4), hull)
    assert fe.inside_hull((0.3, 0.5), hull)  # boundary
    assert not fe.inside_hull((0.1, 0.5), hull)


def test_degenerate_hulls():
    assert fe.convex_hull([(0.1, 0.1)]) == [(0.1, 0.1)]
    assert not fe.inside_hull((0.2, 0.2), [(0.1, 0.1)])
    line = fe.convex_hull([(0.1, 0.1), (0.3, 0.3), (0.2, 0.2)])
    assert fe.inside_hull((0.2, 0.2), line)


def test_distance_is_aspect_corrected():
    assert fe.distance((0, 0), (0.1, 0)) == pytest.approx(0.1 * fe.IMAGE_ASPECT)
    assert fe.distance((0, 0), (0, 0.1)) == pytest.approx(0.1)


@pytest.mark.parametrize(
    "point, verdict",
    [((0.5, 0.52), "familiar"), ((0.4, 0.4), "edge"), ((0.27, 0.4), "edge"), ((0.05, 0.5), "unfamiliar")],
)
def test_verdicts(point, verdict):
    assert fe.assess(point, DEMOS)["verdict"] == verdict


def test_direction_words():
    assert fe.direction_words((0.05, 0.5), DEMOS) == "further left than any demo"
    assert fe.direction_words((0.95, 0.05), DEMOS) == "further right and up than any demo"
    assert fe.direction_words((0.5, 0.95), DEMOS) == "further down than any demo"
    assert "within" in fe.direction_words((0.4, 0.4), DEMOS)


def test_coverage_roundtrip_and_missing(tmp_path):
    path = fe.write_coverage("ds", [{"sequence": "s0", "x": 0.123456, "y": 0.5, "confidence": 0.9}], tmp_path)
    assert path == tmp_path / "ds.json"
    assert fe.read_coverage("ds", tmp_path) == [{"sequence": "s0", "x": 0.1235, "y": 0.5, "confidence": 0.9}]
    assert fe.read_coverage("nope", tmp_path) == []
    (tmp_path / "bad.json").write_text("{not json")
    assert fe.read_coverage("bad", tmp_path) == []


def test_coverage_contract(tmp_path):
    cov = checker(tmp_path, None).coverage(SKILL)
    assert cov["ok"] and cov["skill"] == "pick_place_x" and cov["target"] == "reindeer"
    assert cov["demo_positions"][0].keys() == {"x", "y", "sequence"}
    assert len(cov["demo_positions"]) == len(DEMOS)


def test_coverage_missing_file(tmp_path):
    cov = checker(tmp_path, None, rows=False).coverage(SKILL)
    assert cov["ok"] is False and cov["demo_positions"] == []


def test_check_contract_unfamiliar(tmp_path):
    out = checker(tmp_path, at(0.05, 0.5)).check(SKILL)
    assert out["ok"] and out["verdict"] == "unfamiliar"
    assert out["position"] == {"x": 0.05, "y": 0.5}
    assert out["direction"] == "further left than any demo"
    assert out["inside_demo_area"] is False
    assert out["demo_count"] == len(DEMOS)
    assert out["frame_path"] == "/tmp/frame.jpg"
    assert "left" in out["summary"] and "reindeer" in out["summary"]
    for key in ("skill", "target", "nearest_demo_distance"):
        assert key in out


def test_check_familiar(tmp_path):
    out = checker(tmp_path, at(0.5, 0.5)).check(SKILL)
    assert out["verdict"] == "familiar" and out["nearest_demo_distance"] == 0.0


def test_check_unknown_not_found(tmp_path):
    out = checker(tmp_path, None).check(SKILL)
    assert out["verdict"] == "unknown" and out["position"] is None
    assert "cannot see" in out["summary"]


def test_check_unknown_no_coverage(tmp_path):
    out = checker(tmp_path, at(0.5, 0.5), rows=False).check(SKILL)
    assert out["verdict"] == "unknown" and out["demo_count"] == 0


def test_check_unknown_without_target(tmp_path):
    out = checker(tmp_path, at(0.5, 0.5)).check(SimpleNamespace(id="x", target=None, dataset="ds"))
    assert out["verdict"] == "unknown"


def test_check_survives_camera_and_detector_errors(tmp_path):
    class Boom:
        last_path = None

        def grab(self):
            raise RuntimeError("no camera")

    c = checker(tmp_path, None)
    c.frames = Boom()
    out = c.check(SKILL)
    assert out["ok"] is False and out["verdict"] == "unknown" and out["summary"]
    c.frames = FakeFrames()
    c.detector = SimpleNamespace(locate=lambda j, t: (_ for _ in ()).throw(ValueError("bad")))
    assert c.check(SKILL)["verdict"] == "unknown"
