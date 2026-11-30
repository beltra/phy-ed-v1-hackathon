"""Any-colour cube detector for the cube-stacking skill: no training, geometry only.

The table is white and uniformly lit, so a cube is whatever is saturated or dark against it.
The orange SO-101 arm (and its black motors and cables) is masked out first: an orange cube is
told apart from the arm by size, since the arm is several times larger than one cube.
Positions are normalized image coordinates (0-1, origin top-left), like brain.detector.
"""

from __future__ import annotations

import cv2
import numpy as np

from brain.detector import _decode, _result

TARGETS = ("cubes", "cube")

_SCALE = 2
_MIN_SATURATION = 70  # after the table is normalised to neutral grey; coloured cubes sit well above
_MAX_VALUE = 95  # black and dark brown cubes; the white table is above 150 even in shadow
_MIN_AREA_PX = 1000  # full-resolution pixels; a cube seen from above is about 40-60 px wide
_MAX_AREA_PX = 9000  # a cube or a short tower; the arm is far larger
_MIN_FILL = 0.40  # blob area over bounding-box area; a rotated square is at least about 0.5
_MAX_ASPECT = 2.2
_ARM_MIN_PX = 2200  # half-resolution pixels of one connected orange region that must be the arm
_ARM_GROW_PX = 14  # half-resolution dilation of the arm mask to cover its black motors and cables
_MAX_ARM_ADJACENT = 0.30  # share of a blob's surrounding ring inside the arm mask


def _arm_mask(hsv: np.ndarray) -> np.ndarray:
    orange = cv2.inRange(hsv, (5, 150, 120), (25, 255, 255))
    orange = cv2.morphologyEx(orange, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    count, labels, stats, _ = cv2.connectedComponentsWithStats(orange)
    big = np.isin(labels, [k for k in range(1, count) if stats[k, 4] >= _ARM_MIN_PX]).astype(np.uint8)
    grow = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * _ARM_GROW_PX + 1,) * 2)
    return cv2.dilate(big, grow) > 0


def find_cubes(bgr: np.ndarray) -> list[dict]:
    """Cube candidates as normalized detections, most confident first."""
    height, width = bgr.shape[:2]
    small = cv2.resize(bgr, (width // _SCALE, height // _SCALE), interpolation=cv2.INTER_AREA)
    table = np.median(small.reshape(-1, 3), axis=0)
    small = np.clip(small * (table.mean() / np.maximum(table, 1.0)), 0, 255).astype(np.uint8)
    hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
    arm = _arm_mask(hsv)
    mask = ((hsv[..., 1] > _MIN_SATURATION) | (hsv[..., 2] < _MAX_VALUE)).astype(np.uint8)
    mask[arm] = 0
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
    count, labels, stats, _ = cv2.connectedComponentsWithStats(mask)
    found = []
    for k in range(1, count):
        x, y, w, h, area = (int(v) for v in stats[k])
        if not _MIN_AREA_PX <= area * _SCALE ** 2 <= _MAX_AREA_PX:
            continue
        aspect = max(w, h) / max(1, min(w, h))
        fill = area / (w * h)
        if aspect > _MAX_ASPECT or fill < _MIN_FILL:
            continue
        # The table edge shows up as a wedge or sliver against the image border.
        if x == 0 and (y == 0 or h >= 2 * w):
            continue
        pad = 8
        y0, y1, x0, x1 = max(0, y - pad), y + h + pad, max(0, x - pad), x + w + pad
        own = (labels[y0:y1, x0:x1] == k).astype(np.uint8)
        ring = cv2.dilate(own, np.ones((2 * pad + 1, 2 * pad + 1), np.uint8)) > own
        if ring.any() and float(arm[y0:y1, x0:x1][ring].mean()) > _MAX_ARM_ADJACENT:
            continue
        confidence = 0.5 * min(1.0, fill / 0.7) + 0.5 * (1.0 - min(1.0, (aspect - 1.0) / (_MAX_ASPECT - 1.0)))
        found.append(_result(x * _SCALE, y * _SCALE, (x + w) * _SCALE, (y + h) * _SCALE, width, height, confidence))
    return sorted(found, key=lambda f: -f["confidence"])


class CubeDetector:
    """locate_all() returns every cube or tower; locate() satisfies the single-point Locator protocol."""

    def supports(self, target: str) -> bool:
        return target.lower() in TARGETS

    def locate_all(self, jpeg: bytes) -> list[dict]:
        return find_cubes(_decode(jpeg))

    def locate(self, jpeg: bytes, target: str = "cubes") -> dict | None:
        found = self.locate_all(jpeg) if self.supports(target) else []
        return found[0] if found else None
