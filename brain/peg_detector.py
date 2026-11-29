"""Locate the loose rectangle of the pegs task on the top camera.

It reuses the cube blob segmentation (colour-agnostic, arm masked). The peg board and the shapes
seated on it lie along the bottom of the frame (blob centres at y >= 0.73 in all 40 pegs demos),
while the loose rectangle starts near y 0.29. Only blobs above BOARD_TOP_Y count as the loose
rectangle, so a rectangle already seated on its pegs is not found. A board moved up the table
breaks this split.
"""

from __future__ import annotations

from brain.cube_detector import find_cubes
from brain.detector import _decode

TARGETS = ("rectangle",)
BOARD_TOP_Y = 0.65


class PegBlockDetector:
    def supports(self, target: str) -> bool:
        return target.lower() in TARGETS

    def locate(self, jpeg: bytes, target: str = "rectangle") -> dict | None:
        if not self.supports(target):
            return None
        found = [f for f in find_cubes(_decode(jpeg)) if f["y"] < BOARD_TOP_Y]
        return found[0] if found else None
