"""Locate a named object in a top-camera JPEG.

locate() returns {x, y, bbox, confidence} in normalized image coordinates (0-1, origin
top-left; bbox is x0, y0, x1, y1), or None when the object is not found.

ColourBlobDetector is the default: HSV segmentation of the object colour on the white table,
about 1 ms on CPU, no model. It has a profile for the reindeer only (see docs/feasibility.md
for the measured comparison with OWLv2). OwlV2Detector is the open-vocabulary fallback for
objects without a profile; it needs the `transformers` model download and takes seconds on CPU.
"""

from __future__ import annotations

import io
from dataclasses import dataclass
from typing import Protocol

import cv2
import numpy as np


class Detector(Protocol):
    def locate(self, jpeg: bytes, target: str) -> dict | None: ...


def _decode(jpeg: bytes) -> np.ndarray:
    bgr = cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_COLOR)
    if bgr is None:
        raise ValueError("image could not be decoded")
    return bgr


def _result(x0: float, y0: float, x1: float, y1: float, width: int, height: int, confidence: float) -> dict:
    bbox = [round(x0 / width, 4), round(y0 / height, 4), round(x1 / width, 4), round(y1 / height, 4)]
    return {
        "x": round((bbox[0] + bbox[2]) / 2, 4),
        "y": round((bbox[1] + bbox[3]) / 2, 4),
        "bbox": bbox,
        "confidence": round(float(confidence), 3),
    }


@dataclass(frozen=True)
class ColourProfile:
    hsv_low: tuple[int, int, int]
    hsv_high: tuple[int, int, int]
    min_area_px: int
    max_area_px: int
    # Pixels this saturated red within `ring_px` of a blob mean it belongs to the red/white Santa
    # figurine (its face has the same brown-pink hue as the reindeer), not to the target.
    max_red_neighbours: int = 20
    ring_px: int = 14
    # Blobs this close to the top edge are the red box's shadow edge, not figurines.
    min_top_px: int = 8


# Tuned on the 10 reindeer demo first frames (640x480, white table, orange arm at the right).
PROFILES: dict[str, ColourProfile] = {
    "reindeer": ColourProfile((4, 90, 35), (22, 255, 150), min_area_px=150, max_area_px=900),
}


class ColourBlobDetector:
    def __init__(self, profiles: dict[str, ColourProfile] | None = None) -> None:
        self.profiles = profiles or PROFILES

    def supports(self, target: str) -> bool:
        return target in self.profiles

    def locate(self, jpeg: bytes, target: str) -> dict | None:
        profile = self.profiles.get(target)
        if profile is None:
            return None
        bgr = _decode(jpeg)
        height, width = bgr.shape[:2]
        hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
        mask = cv2.inRange(hsv, profile.hsv_low, profile.hsv_high)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
        red = (((hsv[..., 0] < 4) | (hsv[..., 0] > 170)) & (hsv[..., 1] > 120) & (hsv[..., 2] > 90)).astype(np.uint8)
        count, _, stats, _ = cv2.connectedComponentsWithStats(mask)
        best = None
        for k in range(1, count):
            x, y, w, h, area = (int(v) for v in stats[k])
            if not profile.min_area_px <= area <= profile.max_area_px or y < profile.min_top_px:
                continue
            pad = profile.ring_px
            if int(red[max(0, y - pad): y + h + pad, max(0, x - pad): x + w + pad].sum()) > profile.max_red_neighbours:
                continue
            if best is None or area > best[4]:
                best = (x, y, w, h, area)
        if best is None:
            return None
        x, y, w, h, area = best
        # Heuristic, not a calibrated probability: larger, more compact blobs score higher.
        confidence = min(0.95, 0.4 + 0.5 * min(1.0, area / 500) * (area / (w * h)) / 0.6)
        return _result(x, y, x + w, y + h, width, height, confidence)


class OwlV2Detector:
    """Open-vocabulary detector (google/owlv2-base-patch16-ensemble, 155M parameters)."""

    PROMPTS = {
        "reindeer": "a small brown toy reindeer",
        "santa": "a toy santa claus",
        "snowman": "a toy snowman",
    }

    def __init__(self, model_name: str = "google/owlv2-base-patch16-ensemble", device: str = "cpu", threshold: float = 0.1) -> None:
        self.model_name = model_name
        self.device = device
        self.threshold = threshold
        self._processor = None
        self._model = None

    def _load(self) -> None:
        if self._model is None:
            from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor

            self._processor = AutoProcessor.from_pretrained(self.model_name)
            self._model = AutoModelForZeroShotObjectDetection.from_pretrained(self.model_name).to(self.device).eval()

    def locate(self, jpeg: bytes, target: str) -> dict | None:
        import torch
        from PIL import Image

        self._load()
        image = Image.open(io.BytesIO(jpeg)).convert("RGB")
        width, height = image.size
        prompts = [[self.PROMPTS.get(target, f"a toy {target}")]]
        inputs = self._processor(text=prompts, images=image, return_tensors="pt").to(self.device)
        with torch.no_grad():
            outputs = self._model(**inputs)
        # OWLv2 pads the image to a square, so boxes are relative to the longer side.
        side = max(width, height)
        found = self._processor.post_process_grounded_object_detection(
            outputs, threshold=self.threshold, target_sizes=[(side, side)])[0]
        if len(found["scores"]) == 0:
            return None
        i = int(found["scores"].argmax())
        x0, y0, x1, y1 = (float(v) for v in found["boxes"][i])
        return _result(x0, y0, x1, y1, width, height, float(found["scores"][i]))


class DefaultDetector:
    """Colour blobs where a profile exists (fast, no model), OWLv2 otherwise."""

    def __init__(self, fallback: Detector | None = None) -> None:
        self.colour = ColourBlobDetector()
        self.fallback = fallback

    def locate(self, jpeg: bytes, target: str) -> dict | None:
        if self.colour.supports(target):
            return self.colour.locate(jpeg, target)
        if self.fallback is None:
            self.fallback = OwlV2Detector()
        return self.fallback.locate(jpeg, target)
