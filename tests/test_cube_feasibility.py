"""Offline tests: cube detector on synthetic images and the multi-cube feasibility path."""

from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np

from brain import feasibility as fe
from brain.cube_detector import CubeDetector

WIDTH, HEIGHT, SIDE = 640, 480, 44
SKILL = SimpleNamespace(id="stack_tower", target="cubes", dataset="cubes_ds")
BGR = {"red": (30, 30, 200), "green": (40, 110, 30), "blue": (170, 60, 20), "yellow": (40, 210, 220),
       "black": (35, 35, 40), "orange": (30, 110, 235)}


def canvas(*cubes: tuple[str, float, float]) -> bytes:
    """White table with a square per (colour, x, y) in normalized coordinates."""
    img = np.full((HEIGHT, WIDTH, 3), 225, np.uint8)
    for colour, x, y in cubes:
        cx, cy = int(x * WIDTH), int(y * HEIGHT)
        img[cy - SIDE // 2:cy + SIDE // 2, cx - SIDE // 2:cx + SIDE // 2] = BGR[colour]
    return cv2.imencode(".jpg", img)[1].tobytes()


class Frames:
    last_path = Path("/tmp/frame.jpg")

    def __init__(self, jpeg: bytes):
        self.jpeg = jpeg

    def grab(self) -> bytes:
        return self.jpeg


class Boom:
    def locate_all(self, jpeg):
        raise RuntimeError("boom")


def write_demos(tmp_path, points, per_demo=3):
    rows = [{"sequence": f"cubes_ds_episode_{i // per_demo:06d}", "x": x, "y": y} for i, (x, y) in enumerate(points)]
    fe.write_coverage("cubes_ds", rows, tmp_path)


GRID = [(x, y) for x in (0.3, 0.45, 0.6) for y in (0.3, 0.5, 0.7)]


def test_detects_every_colour_at_the_right_place():
    cubes = [("red", 0.2, 0.2), ("green", 0.5, 0.2), ("blue", 0.2, 0.7), ("yellow", 0.5, 0.7), ("black", 0.35, 0.45),
             ("orange", 0.65, 0.45)]
    found = CubeDetector().locate_all(canvas(*cubes))
    assert len(found) == len(cubes)
    for _, x, y in cubes:
        assert any(abs(f["x"] - x) < 0.02 and abs(f["y"] - y) < 0.02 for f in found)


def test_empty_table_finds_nothing():
    det = CubeDetector()
    assert det.locate_all(canvas()) == []
    assert det.locate(canvas(), "cubes") is None


def test_ignores_elongated_and_tiny_blobs():
    img = np.full((HEIGHT, WIDTH, 3), 225, np.uint8)
    img[100:110, 100:300] = BGR["red"]
    img[300:308, 300:308] = BGR["blue"]
    assert CubeDetector().locate_all(cv2.imencode(".jpg", img)[1].tobytes()) == []


def test_large_orange_region_is_the_arm_not_a_cube():
    img = np.full((HEIGHT, WIDTH, 3), 225, np.uint8)
    img[60:300, 470:640] = BGR["orange"]
    jpeg = cv2.imencode(".jpg", np.where(img == 0, 0, img))[1].tobytes()
    assert CubeDetector().locate_all(jpeg) == []


def test_locate_is_the_locator_protocol():
    det = CubeDetector()
    assert det.locate(canvas(("red", 0.3, 0.3), ("blue", 0.6, 0.6)), "cubes") is not None
    assert det.locate(canvas(("red", 0.3, 0.3)), "reindeer") is None


def test_familiar_cubes_give_familiar_verdict(tmp_path):
    write_demos(tmp_path, GRID)
    checker = fe.FeasibilityChecker(Frames(canvas(("red", 0.3, 0.3), ("blue", 0.6, 0.7))), object(), tmp_path,
                                    cube_detector=CubeDetector())
    out = checker.check(SKILL)
    assert out["verdict"] == "familiar" and out["cube_count"] == 2
    assert out["demo_count"] == 3
    assert out["summary"].startswith("All 2 cubes")


def test_worst_cube_decides_and_summary_names_direction(tmp_path):
    write_demos(tmp_path, GRID)
    checker = fe.FeasibilityChecker(Frames(canvas(("red", 0.3, 0.3), ("blue", 0.08, 0.5))), object(), tmp_path,
                                    cube_detector=CubeDetector())
    out = checker.check(SKILL)
    assert out["verdict"] == "unfamiliar"
    assert [c["verdict"] for c in sorted(out["cubes"], key=lambda c: c["position"]["x"])] == ["unfamiliar", "familiar"]
    assert out["position"]["x"] < 0.15
    assert out["summary"] == ("One cube is further left than any of my 3 demos. "
                              "I may not manage, but I can try.")


def test_detector_with_locate_all_is_used_without_cube_detector(tmp_path):
    write_demos(tmp_path, GRID)
    out = fe.FeasibilityChecker(Frames(canvas(("red", 0.3, 0.3))), CubeDetector(), tmp_path).check(SKILL)
    assert out["verdict"] == "familiar" and out["cube_count"] == 1


def test_no_cubes_visible_is_unknown(tmp_path):
    write_demos(tmp_path, GRID)
    out = fe.FeasibilityChecker(Frames(canvas()), object(), tmp_path, cube_detector=CubeDetector()).check(SKILL)
    assert out["ok"] and out["verdict"] == "unknown" and out["cubes"] == []
    assert "cannot see any cube" in out["summary"]


def test_detector_error_is_reported(tmp_path):
    write_demos(tmp_path, GRID)
    out = fe.FeasibilityChecker(Frames(canvas()), object(), tmp_path, cube_detector=Boom()).check(SKILL)
    assert not out["ok"] and "boom" in out["error"]


def test_figurine_path_is_unchanged(tmp_path):
    write_demos(tmp_path, GRID)

    class Single:
        def locate(self, jpeg, target):
            return {"x": 0.3, "y": 0.3, "confidence": 0.9}

    skill = SimpleNamespace(id="pick", target="reindeer", dataset="cubes_ds")
    out = fe.FeasibilityChecker(Frames(b""), Single(), tmp_path, cube_detector=Boom()).check(skill)
    assert out["verdict"] == "familiar" and "cubes" not in out
