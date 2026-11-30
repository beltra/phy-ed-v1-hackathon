"""Offline tests for the figurine detector, the training helpers and local-dataset coverage.

The synthetic scenes only exercise segmentation and the decision logic; the real-frame test
uses a downsized top-camera frame of the new table (tests/fixtures) and the shipped model.
"""

import json
import sys
from pathlib import Path

import cv2
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from brain import detector as det

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "scripts"))
import build_coverage as bc  # noqa: E402
import train_figurine_detector as tr  # noqa: E402

FIXTURE = Path(__file__).parent / "fixtures" / "new_table_all_three.jpg"
# Boxes (x0, y0, x1, y1 in 640x480 pixels) of the three figurines in the fixture, checked by eye.
FIXTURE_BOXES = {"reindeer": (212, 360, 242, 406), "santa": (320, 250, 366, 300), "snowman": (78, 202, 128, 242)}


def _jpeg(bgr) -> bytes:
    ok, buf = cv2.imencode(".jpg", bgr, [cv2.IMWRITE_JPEG_QUALITY, 90])
    assert ok
    return buf.tobytes()


def _table() -> np.ndarray:
    image = np.full((480, 640, 3), (236, 232, 228), np.uint8)
    # Soft lighting gradient, as on the real table.
    ramp = np.linspace(0.93, 1.0, 640, dtype=np.float32)[None, :, None]
    return np.clip(image * ramp, 0, 255).astype(np.uint8)


def _scene() -> np.ndarray:
    image = _table()
    cv2.rectangle(image, (60, 300), (100, 340), (50, 70, 110), -1)  # small brown figurine (less saturated than the arm)
    cv2.rectangle(image, (300, 100), (350, 160), (40, 30, 200), -1)  # red figurine
    cv2.rectangle(image, (520, 60), (640, 300), (30, 140, 245), -1)  # arm: large bright orange
    cv2.rectangle(image, (180, 0), (330, 70), (30, 30, 190), -1)  # red box at the top
    cv2.rectangle(image, (0, 100), (20, 160), (30, 40, 30), -1)  # dark table edge at the left border
    return image


def _boxes_overlap(a, b) -> bool:
    return a[0] < b[2] and b[0] < a[2] and a[1] < b[3] and b[1] < a[3]


def test_find_blobs_keeps_figurines_and_drops_arm_box_and_edge():
    blobs, _ = det.find_blobs(_scene())
    boxes = [b["bbox"] for b in blobs]
    assert any(_boxes_overlap(b, (60, 300, 100, 340)) for b in boxes)
    assert any(_boxes_overlap(b, (300, 100, 350, 160)) for b in boxes)
    assert not any(_boxes_overlap(b, (560, 100, 640, 280)) for b in boxes), "arm must be cut out"
    assert not any(b[0] == 0 for b in boxes), "left-border sliver must be dropped"
    assert all(len(b["features"]) == det.N_FEATURES for b in blobs)


def test_empty_table_yields_no_blobs_and_no_detection():
    jpeg = _jpeg(_table())
    assert det.find_blobs(_table())[0] == []
    assert det.FigurineDetector().locate(jpeg, "reindeer") is None


def test_blob_features_are_finite_and_bounded():
    blobs, _ = det.find_blobs(_scene())
    for blob in blobs:
        assert np.isfinite(blob["features"]).all()
        assert (blob["features"][: det._HUE_BINS + 5] >= 0).all()
        assert (blob["features"][: det._HUE_BINS + 5] <= 1.0001).all()


def _model(tmp_path, bias) -> Path:
    """A model whose output ignores the input and always has softmax(bias)."""
    n, hidden, k = det.N_FEATURES, 2, len(det.CLASSES)
    model = {"classes": list(det.CLASSES), "mean": [0.0] * n, "scale": [1.0] * n,
             "w1": [[0.0] * hidden for _ in range(n)], "b1": [0.0] * hidden,
             "w2": [[0.0] * k for _ in range(hidden)], "b2": bias}
    path = tmp_path / "model.json"
    path.write_text(json.dumps(model))
    return path


def test_min_confidence_turns_a_weak_blob_into_a_miss(tmp_path):
    jpeg = _jpeg(_scene())
    # softmax([2, 0, 0, 0]) gives the reindeer class 0.711 on every blob.
    path = _model(tmp_path, [2.0, 0.0, 0.0, 0.0])
    hit = det.FigurineDetector(path, min_confidence=0.6).locate(jpeg, "reindeer")
    assert hit is not None and 0.70 < hit["confidence"] < 0.72
    assert det.FigurineDetector(path, min_confidence=0.8).locate(jpeg, "reindeer") is None
    assert det.FigurineDetector(path, min_confidence=0.6).locate(jpeg, "santa") is None


def test_result_is_normalised_and_ordered(tmp_path):
    hit = det.FigurineDetector(_model(tmp_path, [4.0, 0, 0, 0]), 0.5).locate(_jpeg(_scene()), "reindeer")
    x0, y0, x1, y1 = hit["bbox"]
    assert 0 <= x0 < x1 <= 1 and 0 <= y0 < y1 <= 1
    assert hit["x"] == pytest.approx((x0 + x1) / 2, abs=1e-3)
    assert hit["y"] == pytest.approx((y0 + y1) / 2, abs=1e-3)


def test_supports_only_the_three_figurines():
    detector = det.FigurineDetector()
    assert [detector.supports(t) for t in ("reindeer", "santa", "snowman", "other", "robot")] == [True, True, True, False, False]
    assert detector.locate(_jpeg(_scene()), "robot") is None


def test_undecodable_image_raises():
    with pytest.raises(ValueError):
        det.FigurineDetector().locate(b"not an image", "reindeer")


def test_second_target_on_the_same_frame_reuses_the_segmentation(monkeypatch):
    detector = det.FigurineDetector()
    jpeg = _jpeg(_scene())
    detector.locate(jpeg, "reindeer")
    monkeypatch.setattr(det, "find_blobs", lambda *_: pytest.fail("frame was segmented twice"))
    detector.locate(jpeg, "santa")


@pytest.mark.skipif(not FIXTURE.exists(), reason="fixture image missing")
@pytest.mark.parametrize("target", ["reindeer", "santa", "snowman"])
def test_real_new_table_frame_finds_each_target(target):
    found = det.DefaultDetector().locate(FIXTURE.read_bytes(), target)
    assert found is not None, f"{target} not found"
    x, y = found["x"] * 640, found["y"] * 480
    x0, y0, x1, y1 = FIXTURE_BOXES[target]
    assert x0 <= x <= x1 and y0 <= y <= y1


def test_default_detector_uses_the_fallback_only_for_unknown_targets():
    class Fallback:
        def __init__(self):
            self.calls = []

        def locate(self, jpeg, target):
            self.calls.append(target)
            return {"x": 0.5, "y": 0.5, "bbox": [0.4, 0.4, 0.6, 0.6], "confidence": 0.9}

    fallback = Fallback()
    default = det.DefaultDetector(fallback=fallback)
    default.locate(_jpeg(_table()), "santa")
    assert fallback.calls == []
    assert default.locate(_jpeg(_table()), "mug")["x"] == 0.5
    assert fallback.calls == ["mug"]


# -- training helpers --------------------------------------------------------------------------


def test_iou_and_blob_class():
    assert tr.iou((0, 0, 10, 10), (0, 0, 10, 10)) == 1.0
    assert tr.iou((0, 0, 10, 10), (20, 20, 30, 30)) == 0.0
    labels = {"santa": [[100, 100, 150, 150]], "ignore": [[300, 300, 400, 400]]}
    assert tr.blob_class([102, 102, 148, 152], labels) == "santa"
    assert tr.blob_class([200, 200, 240, 240], labels) == "other"
    assert tr.blob_class([320, 320, 380, 380], labels) is None


def test_fit_separates_synthetic_classes_and_produces_a_loadable_model(tmp_path):
    rng = np.random.default_rng(0)
    n = det.N_FEATURES
    centres = rng.normal(0, 3, (len(det.CLASSES), n))
    y = np.repeat(np.arange(len(det.CLASSES)), 40)
    x = centres[y] + rng.normal(0, 0.5, (len(y), n))
    model = tr.fit(x, y)
    path = tmp_path / "m.json"
    path.write_text(json.dumps(model))
    detector = det.FigurineDetector(path)
    predicted = [int(np.argmax(detector.classify(row))) for row in x]
    assert np.mean(np.array(predicted) == y) > 0.97


def test_in_split_separates_episodes_and_keeps_live_frames_out_of_episode_splits():
    assert tr.in_split("ds_t2__ep004__f00000.jpg", "even") and not tr.in_split("ds_t2__ep005__f00000.jpg", "even")
    assert tr.in_split("ds_t2__ep005__f00000.jpg", "odd")
    assert not tr.in_split("rollout_x__ep000__f00001.jpg", "t2even")
    assert tr.in_split("live__2026.jpg", "all") and not tr.in_split("live__2026.jpg", "even")


def test_augmented_mirror_flips_boxes():
    image = np.zeros((480, 640, 3), np.uint8)
    out, boxes = tr.augmented(image, {"santa": [[10, 20, 50, 60]]}, 4)
    assert boxes["santa"] == [[590, 20, 630, 60]]
    assert out.shape == image.shape


# -- coverage from a local dataset ---------------------------------------------------------------


def _png(value: int) -> bytes:
    ok, buf = cv2.imencode(".png", np.full((48, 64, 3), value, np.uint8))
    assert ok
    return buf.tobytes()


@pytest.fixture
def local_dataset(tmp_path):
    root = tmp_path / "claudeo_bisio_pick_x"
    (root / "data" / "chunk-000").mkdir(parents=True)
    img = pa.struct([("bytes", pa.binary()), ("path", pa.string())])
    for ep, length in enumerate([3, 2]):
        table = pa.table({
            bc.TOP_KEY: pa.array([{"bytes": _png(ep * 50 + i), "path": "x.png"} for i in range(length)], img),
            "frame_index": pa.array(range(length), pa.int64()),
            "episode_index": pa.array([ep] * length, pa.int64()),
        })
        pq.write_table(table, root / "data" / "chunk-000" / f"file-{ep:03d}.parquet")
    return root


def test_first_frames_from_dataset_returns_frame_zero_per_episode(local_dataset):
    frames = bc.first_frames_from_dataset(local_dataset)
    assert [name for name, _ in frames] == ["claudeo_bisio_pick_x_episode_000000", "claudeo_bisio_pick_x_episode_000001"]
    means = [cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR).mean() for _, data in frames]
    assert means == pytest.approx([0, 50], abs=1)


def test_first_frames_from_dataset_rejects_a_directory_without_data(tmp_path):
    with pytest.raises(RuntimeError):
        bc.first_frames_from_dataset(tmp_path)


def test_locate_all_skips_misses_and_draws_overlay(local_dataset):
    class Detector:
        def locate(self, jpeg, target):
            mean = cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_COLOR).mean()
            return None if mean > 25 else {"x": 0.25, "y": 0.5, "bbox": [0, 0, 1, 1], "confidence": 0.9}

    rows, base = bc.locate_all(bc.first_frames_from_dataset(local_dataset), Detector(), "santa")
    assert [r["sequence"][-6:] for r in rows] == ["000000"]
    assert base is not None
    overlay = bc.draw_overlay(base, rows)
    assert overlay.shape == base.shape and (overlay != base).any()
