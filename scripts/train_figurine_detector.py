"""Fit the classifier of brain.detector.FigurineDetector from labelled frames.

    uv run python scripts/train_figurine_detector.py [--split even|odd|t2even|all] [--out PATH]

Reads data/detector_eval/labels.json ({frame: {target: [[x0, y0, x1, y1], ...], "ignore": [...]}},
pixel boxes of every visible figurine; "ignore" boxes mark ambiguous blobs that are skipped) and the
frames in data/detector_eval/frames. A candidate blob gets the class of a labelled box when its
centre is inside the box and the IoU is at least 0.3; every other blob is "other". --split even
trains on even episode numbers only, which leaves the odd ones for scripts/eval_detector.py (t2even
also drops the rollout frames, so those are an unseen camera view); --split all trains on every
labelled frame (the model that ships). --exclude live keeps the live frame out for a held-out check.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

import cv2
import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from brain.detector import CLASSES, FIGURINE_MODEL_PATH, find_blobs  # noqa: E402

EVAL_DIR = REPO_ROOT / "data" / "detector_eval"
# A blob counts as a labelled figurine when its centre is inside the box and the overlap is this large.
MIN_IOU = 0.3
EPISODE_RE = re.compile(r"__ep(\d+)__")


def episode_of(frame: str) -> int | None:
    match = EPISODE_RE.search(frame)
    return int(match.group(1)) if match else None


def in_split(frame: str, split: str) -> bool:
    if split == "all":
        return True
    episode = episode_of(frame)
    if episode is None:
        return False
    if split == "t2even":
        return "_t2__" in frame and episode % 2 == 0
    return episode % 2 == (1 if split == "odd" else 0)


def iou(a, b) -> float:
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union else 0.0


def blob_class(bbox, labels: dict) -> str | None:
    """Class of a blob from the labelled boxes; None when it sits in an "ignore" box."""
    cx, cy = (bbox[0] + bbox[2]) / 2, (bbox[1] + bbox[3]) / 2
    if any(b[0] <= cx <= b[2] and b[1] <= cy <= b[3] for b in labels.get("ignore", [])):
        return None
    best, best_iou = "other", MIN_IOU
    for target in CLASSES[:-1]:
        for box in labels.get(target, []):
            value = iou(bbox, box)
            if value >= best_iou and box[0] <= cx <= box[2] and box[1] <= cy <= box[3]:
                best, best_iou = target, value
    return best


def augmented(bgr: np.ndarray, boxes: dict, variant: int) -> tuple[np.ndarray, dict]:
    """Lighting and mirror variants of a labelled frame: the camera and the lamps differ between
    sessions, and a mirrored scene is equally plausible for blob colour and shape."""
    if variant == 0:
        return bgr, boxes
    height, width = bgr.shape[:2]
    image = bgr.astype(np.float32) / 255
    if variant == 1:
        image = image ** 0.6  # brighter, washed-out exposure
    elif variant == 2:
        image = image * np.array([1.0, 0.92, 0.82], np.float32)  # warm cast
    elif variant == 3:
        image = image * np.array([0.85, 0.95, 1.05], np.float32) * 0.85  # cool and dim
    out = np.clip(image * 255, 0, 255).astype(np.uint8)
    if variant in (5, 6):
        # Overexposed camera: colours drift in hue, lose saturation and brighten.
        hsv = cv2.cvtColor(out, cv2.COLOR_BGR2HSV).astype(np.float32)
        hsv[..., 0] = (hsv[..., 0] + (-6 if variant == 5 else 6)) % 180
        hsv[..., 1] *= 0.7
        hsv[..., 2] = 255 * (hsv[..., 2] / 255) ** 0.7
        out = cv2.cvtColor(np.clip(hsv, 0, 255).astype(np.uint8), cv2.COLOR_HSV2BGR)
    if variant == 4:
        out = np.ascontiguousarray(out[:, ::-1])
        boxes = {k: [[width - b[2], b[1], width - b[0], b[3]] for b in v] for k, v in boxes.items()}
    return out, boxes


def build_dataset(labels: dict, frames_dir: Path, frames: list[str], variants: int = 7) -> tuple[np.ndarray, np.ndarray]:
    xs, ys = [], []
    for name in frames:
        original = cv2.imread(str(frames_dir / name))
        for variant in range(variants):
            bgr, boxes = augmented(original, labels[name], variant)
            blobs, _ = find_blobs(bgr)
            for blob in blobs:
                cls = blob_class(blob["bbox"], boxes)
                if cls is not None:
                    xs.append(blob["features"])
                    ys.append(CLASSES.index(cls))
    return np.array(xs), np.array(ys)


def fit(x: np.ndarray, y: np.ndarray, hidden: int = 24, l2: float = 1e-3, steps: int = 2500, lr: float = 0.01, seed: int = 0) -> dict:
    """One tanh hidden layer and a softmax output, trained full-batch with Adam."""
    mean = x.mean(0)
    scale = x.std(0) + 1e-6
    z = (x - mean) / scale
    k = len(CLASSES)
    onehot = np.eye(k)[y]
    # Balanced class weights: "other" blobs outnumber each figurine several times over.
    counts = np.bincount(y, minlength=k).astype(float)
    sample_w = (len(y) / (k * np.maximum(counts, 1)))[y][:, None] / len(y)
    rng = np.random.default_rng(seed)
    params = {"w1": rng.normal(0, 1 / np.sqrt(z.shape[1]), (z.shape[1], hidden)), "b1": np.zeros(hidden),
              "w2": rng.normal(0, 1 / np.sqrt(hidden), (hidden, k)), "b2": np.zeros(k)}
    moment = {name: np.zeros_like(v) for name, v in params.items()}
    velocity = {name: np.zeros_like(v) for name, v in params.items()}
    for step in range(1, steps + 1):
        h = np.tanh(z @ params["w1"] + params["b1"])
        logits = h @ params["w2"] + params["b2"]
        logits -= logits.max(1, keepdims=True)
        p = np.exp(logits)
        p /= p.sum(1, keepdims=True)
        d_logits = (p - onehot) * sample_w
        d_h = (d_logits @ params["w2"].T) * (1 - h ** 2)
        grads = {"w2": h.T @ d_logits + l2 * params["w2"], "b2": d_logits.sum(0),
                 "w1": z.T @ d_h + l2 * params["w1"], "b1": d_h.sum(0)}
        for name, grad in grads.items():
            moment[name] = 0.9 * moment[name] + 0.1 * grad
            velocity[name] = 0.999 * velocity[name] + 0.001 * grad ** 2
            update = (moment[name] / (1 - 0.9 ** step)) / (np.sqrt(velocity[name] / (1 - 0.999 ** step)) + 1e-8)
            params[name] = params[name] - lr * update
    return {"classes": list(CLASSES), "mean": mean.tolist(), "scale": scale.tolist(),
            **{name: np.round(v, 5).tolist() for name, v in params.items()}}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--split", choices=["even", "odd", "t2even", "all"], default="all")
    parser.add_argument("--exclude", action="append", default=[], help="drop frames whose name contains this text")
    parser.add_argument("--variants", type=int, default=7, help="1 = original only; then three lighting variants, a mirror and two hue-shifted washed-out variants")
    parser.add_argument("--labels", type=Path, default=EVAL_DIR / "labels.json")
    parser.add_argument("--out", type=Path, default=FIGURINE_MODEL_PATH)
    args = parser.parse_args()
    labels = json.loads(args.labels.read_text())
    frames = sorted(n for n in labels if in_split(n, args.split) and not any(e in n for e in args.exclude))
    x, y = build_dataset(labels, EVAL_DIR / "frames", frames, args.variants)
    model = fit(x, y)
    args.out.write_text(json.dumps(model))
    print(f"{len(frames)} frames, {len(y)} blobs, per class {dict(zip(CLASSES, np.bincount(y, minlength=len(CLASSES)).tolist()))} -> {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
