"""Locate a named object in a top-camera JPEG.

locate() returns {x, y, bbox, confidence} in normalized image coordinates (0-1, origin
top-left; bbox is x0, y0, x1, y1), or None when the object is not found.

FigurineDetector is the default for reindeer, santa and snowman: it segments everything that
differs from the plain table, classifies each blob by colour and shape with a small model fitted
on labelled frames (brain/figurine_model.json), and returns None when no blob is confident
enough. About 10-25 ms per frame on CPU, no network. ColourBlobDetector is the older
single-profile HSV detector (reindeer on last night's setup), kept as a baseline for
scripts/eval_detector.py. OwlV2Detector is an open-vocabulary fallback for objects the figurine
model does not know; it needs a model download and takes seconds on CPU. See
docs/feasibility.md for the measurements.
"""

from __future__ import annotations

import io
import json
from dataclasses import dataclass
from pathlib import Path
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


# Old-setup profile, tuned on the 10 reindeer demo first frames (640x480, white table, orange arm at the right).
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


# -- figurine detector -------------------------------------------------------------------------
#
# The table is a plain light surface, so anything that differs from the local background is a
# candidate: the figurines, but also the arm, the red box, a hand and the table edge. Every
# candidate blob gets a colour/shape feature vector and a small neural classifier (one tanh layer, weights in
# FIGURINE_MODEL_PATH, fitted by scripts/train_figurine_detector.py on labelled frames) scores it
# as reindeer, santa, snowman or "other". A target is reported only when its probability clears
# the threshold, so a miss is None and not another figurine.

FIGURINE_MODEL_PATH = Path(__file__).with_name("figurine_model.json")
CLASSES = ("reindeer", "santa", "snowman", "other")
# Work at half resolution: the figurines are 30-60 px wide in the 640x480 frame.
_SCALE = 2
_BACKGROUND_KERNEL = 41  # median window in half-resolution pixels; wider than any figurine
_DIFF_THRESHOLD = 22.0  # Lab distance from the local background (a and b weighted 1.5)
_SHADOW_MAX_DROP = 70.0  # lightness drop (Lab L, 0-255 scale) up to which a colourless darkening is a shadow
_SHADOW_MAX_CHROMA = 20.0  # weighted a/b change below which a darkening counts as colourless
_MIN_BLOB_PX = 400  # full-resolution pixels; the smallest figurine (reindeer) is about 600
_MAX_BLOB_PX = 4500  # the arm, the red box and a hand are larger than any figurine
_HUE_BINS = 12
_MIN_ARM_PX = 600  # half-resolution pixels of one connected orange region
_MIN_BOX_PX = 1500  # half-resolution pixels of one connected red region
N_FEATURES = _HUE_BINS + 15
_ARM_FEATURE = _HUE_BINS + 4  # index of the bright-orange fraction in the feature vector
_MAX_CUT_ADJACENT = 0.45  # share of a blob's surrounding ring inside the cut regions; labelled figurines peak at 0.30
_MAX_ARM_FRACTION = 0.45  # blobs this orange are the arm, not a figurine


def _hue_bin(hue: np.ndarray) -> np.ndarray:
    # Shifted by half a bin so red (hue wraps around 0) falls into one bin.
    return ((hue.astype(np.int32) + 7) % 180) // 15


def blob_features(hsv: np.ndarray, mask: np.ndarray, bbox: tuple[int, int, int, int], area_px: float) -> np.ndarray:
    """Feature vector of one blob: hue histogram of saturated pixels, achromatic fractions
    (white, grey, dark), the bright orange of the arm, brightness statistics, how the dark and
    white pixels split between the upper and lower half, size and shape. `mask` is the blob's
    pixel mask in the same frame as `hsv`."""
    x, y, w, h = bbox
    inside = mask[y: y + h, x: x + w]
    patch = hsv[y: y + h, x: x + w][inside]
    hue, sat, val = patch[:, 0], patch[:, 1], patch[:, 2]
    total = max(1, len(patch))
    chroma = (sat >= 70) & (val >= 50)
    hist = np.bincount(_hue_bin(hue[chroma]), minlength=_HUE_BINS)[:_HUE_BINS] / total
    white = (sat < 50) & (val >= 140)
    dark = val < 50
    rows = np.nonzero(inside)[0]
    upper = rows < h / 2
    upper_total = max(1, int(upper.sum()))
    lower_total = max(1, int((~upper).sum()))
    arm = (hue >= 5) & (hue <= 25) & (sat >= 170) & (val >= 140)
    return np.concatenate([hist, [
        float(white.sum()) / total,
        float(((sat < 50) & (val >= 50) & (val < 140)).sum()) / total,
        float(dark.sum()) / total,
        float(((sat >= 50) & (sat < 70) & (val >= 50)).sum()) / total,
        float(arm.sum()) / total,
        sat.mean() / 255, val.mean() / 255, val.std() / 255,
        float((dark | (val < 90))[upper].sum()) / upper_total,
        float(white[~upper].sum()) / lower_total,
        float(chroma[upper].sum()) / upper_total,
        np.log(max(area_px, 1.0)), area_px / max(1, w * h), np.log(max(w, 1) / max(h, 1)),
    ]])


def _large_regions(hsv: np.ndarray) -> np.ndarray:
    """Dilated mask of the orange arm and the red box: saturated orange or red components far
    larger than any figurine part."""
    hue = hsv[..., 0]
    orange = cv2.inRange(hsv, (5, 170, 140), (25, 255, 255))
    red = (((hue <= 6) | (hue >= 170)) & (hsv[..., 1] >= 150) & (hsv[..., 2] >= 60)).astype(np.uint8) * 255
    out = np.zeros(hsv.shape[:2], np.uint8)
    for colour, min_area, grow in ((orange, _MIN_ARM_PX, 9), (red, _MIN_BOX_PX, 7)):
        colour = cv2.morphologyEx(colour, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
        count, labels, stats, _ = cv2.connectedComponentsWithStats(colour)
        big = np.isin(labels, [k for k in range(1, count) if stats[k, 4] >= min_area]).astype(np.uint8)
        out |= cv2.dilate(big, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (grow, grow)))
    return out


def find_blobs(bgr: np.ndarray) -> tuple[list[dict], np.ndarray]:
    """Candidate blobs (full-resolution bbox and area) and the half-resolution HSV image."""
    height, width = bgr.shape[:2]
    small = cv2.resize(bgr, (width // _SCALE, height // _SCALE), interpolation=cv2.INTER_AREA)
    # The table fills most of the frame; scale the channels so its median colour is neutral, which
    # removes the colour cast of different lighting before any colour feature is read.
    table = np.median(small.reshape(-1, 3), axis=0)
    small = np.clip(small * (table.mean() / np.maximum(table, 1.0)), 0, 255).astype(np.uint8)
    lab = cv2.cvtColor(small, cv2.COLOR_BGR2LAB)
    background = cv2.medianBlur(lab, _BACKGROUND_KERNEL)
    delta = lab.astype(np.float32) - background.astype(np.float32)
    chroma = 1.5 * np.hypot(delta[..., 1], delta[..., 2])
    # A cast shadow darkens the table without changing its colour: ignore the lightness change
    # there. Very dark pixels (black parts) still count.
    is_shadow = (delta[..., 0] < 0) & (delta[..., 0] > -_SHADOW_MAX_DROP) & (chroma < _SHADOW_MAX_CHROMA)
    lightness = np.where(is_shadow, 0.0, delta[..., 0])
    mask = (np.hypot(lightness, chroma) > _DIFF_THRESHOLD).astype(np.uint8)
    hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
    # Cut the arm and the red box out first, otherwise a figurine next to them fuses into one
    # oversized blob that is discarded.
    cut = _large_regions(hsv) > 0
    mask[cut] = 0
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7)))
    count, labels, stats, _ = cv2.connectedComponentsWithStats(mask)
    blobs = []
    for k in range(1, count):
        x, y, w, h, area = (int(v) for v in stats[k])
        if not _MIN_BLOB_PX <= area * _SCALE ** 2 <= _MAX_BLOB_PX:
            continue
        # The table edge shows up as a sliver or wedge against the left border.
        if x == 0 and (y == 0 or h >= 2.5 * w):
            continue
        features = blob_features(hsv, labels == k, (x, y, w, h), area)
        # Slivers left over from the arm or box cut sit against the cut region; figurines do not.
        pad = 10
        y0, y1, x0, x1 = max(0, y - pad), y + h + pad, max(0, x - pad), x + w + pad
        own = (labels[y0:y1, x0:x1] == k).astype(np.uint8)
        ring = cv2.dilate(own, np.ones((2 * pad + 1, 2 * pad + 1), np.uint8)) > own
        cut_adjacent = float(cut[y0:y1, x0:x1][ring].mean()) if ring.any() else 0.0
        if cut_adjacent > _MAX_CUT_ADJACENT:
            continue
        features = np.append(features, cut_adjacent)
        if features[_ARM_FEATURE] > _MAX_ARM_FRACTION:
            continue
        blobs.append({
            "bbox": [x * _SCALE, y * _SCALE, (x + w) * _SCALE, (y + h) * _SCALE],
            "area": area * _SCALE ** 2,
            "features": features,
        })
    return blobs, hsv


class FigurineDetector:
    """Segments non-table blobs and classifies them with the fitted model."""

    def __init__(self, model_path: Path | str = FIGURINE_MODEL_PATH, min_confidence: float = 0.6) -> None:
        model = json.loads(Path(model_path).read_text())
        self.classes: list[str] = model["classes"]
        self.mean = np.array(model["mean"])
        self.scale = np.array(model["scale"])
        self.w1 = np.array(model["w1"])
        self.b1 = np.array(model["b1"])
        self.w2 = np.array(model["w2"])
        self.b2 = np.array(model["b2"])
        self.min_confidence = min_confidence
        self._cache_key: bytes | None = None
        self._cache: tuple[list[dict], int, int] | None = None

    def supports(self, target: str) -> bool:
        return target in self.classes and target != "other"

    def classify(self, features: np.ndarray) -> np.ndarray:
        hidden = np.tanh(((features - self.mean) / self.scale) @ self.w1 + self.b1)
        z = hidden @ self.w2 + self.b2
        z = z - z.max()
        p = np.exp(z)
        return p / p.sum()

    def detect(self, jpeg: bytes) -> list[dict]:
        """All candidate blobs with per-class probabilities; the last frame is cached so that
        asking for several targets in a row decodes and segments once."""
        if jpeg != self._cache_key or self._cache is None:
            bgr = _decode(jpeg)
            blobs, _ = find_blobs(bgr)
            for blob in blobs:
                probs = self.classify(blob["features"])
                blob["probs"] = dict(zip(self.classes, (float(v) for v in probs)))
            self._cache_key, self._cache = jpeg, (blobs, bgr.shape[1], bgr.shape[0])
        return self._cache[0]

    def locate(self, jpeg: bytes, target: str) -> dict | None:
        if not self.supports(target):
            return None
        blobs = self.detect(jpeg)
        width, height = self._cache[1:]
        scored = [(b["probs"][target], b) for b in blobs]
        if not scored:
            return None
        confidence, best = max(scored, key=lambda t: t[0])
        if confidence < self.min_confidence:
            return None
        x0, y0, x1, y1 = best["bbox"]
        return _result(x0, y0, x1, y1, width, height, confidence)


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
    """FigurineDetector for the three known figurines, PegBlockDetector for the pegs rectangle;
    OWLv2 only for any other target."""

    def __init__(self, fallback: Detector | None = None, figurines: FigurineDetector | None = None) -> None:
        self.figurines = figurines or FigurineDetector()
        self.fallback = fallback

    def locate(self, jpeg: bytes, target: str) -> dict | None:
        if self.figurines.supports(target):
            return self.figurines.locate(jpeg, target)
        from brain.peg_detector import PegBlockDetector  # imported here: it imports this module

        pegs = PegBlockDetector()
        if pegs.supports(target):
            return pegs.locate(jpeg, target)
        if self.fallback is None:
            self.fallback = OwlV2Detector()
        return self.fallback.locate(jpeg, target)
