"""Build the demo coverage map of a skill from Mosaico.

For every demo sequence `<skill.dataset>_episode_NNNNNN` it reads the first top-camera frame
from Mosaico (topic /observation/images/top, stored as CompressedImage PNG by the LeRobot
bridge), locates the skill's target and writes data/coverage/<dataset>.json plus an overlay
data/coverage/<dataset>.png with all start positions on the first demo's frame.

    uv run python scripts/build_coverage.py pick_place_reindeer

When the sequences are not in Mosaico yet, build the same files from a local LeRobot v3
dataset (first frame of every episode, video=false recordings):

    uv run python scripts/build_coverage.py pick_place_santa --dataset ~/mosaico/data/claudeo_bisio_pick_santa_t2
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import cv2
import numpy as np
import pyarrow.dataset as pa_ds

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from brain.detector import DefaultDetector  # noqa: E402
from brain.feasibility import DEFAULT_COVERAGE_DIR, write_coverage  # noqa: E402
from brain.mosaico_q import EPISODE_RE  # noqa: E402
from brain.registry import load_registry  # noqa: E402

TOP_TOPIC = "/observation/images/top"
TOP_KEY = "observation.images.top"


def first_frame(client, sequence: str, topic: str = TOP_TOPIC) -> bytes:
    """Image bytes of the first message of `topic` in `sequence`."""
    handler = client.sequence_handler(sequence)
    if handler is None:
        raise RuntimeError(f"sequence {sequence} not found")
    topic_handler = handler.get_topic_handler(topic)
    for message in topic_handler.get_data_streamer():
        return bytes(message.data.data)
    raise RuntimeError(f"no messages on {topic} in {sequence}")


def first_frames_from_dataset(root: Path, camera_key: str = TOP_KEY) -> list[tuple[str, bytes]]:
    """(sequence name, image bytes) of frame 0 of every episode of a local LeRobot v3 dataset.

    Sequence names follow the Mosaico convention `<dataset>_episode_NNNNNN` so that the sidecar
    file and the overlay look the same as when they are built from Mosaico.
    """
    files = sorted(Path(root, "data").glob("chunk-*/file-*.parquet"))
    if not files:
        raise RuntimeError(f"no data/chunk-*/file-*.parquet under {root}")
    table = pa_ds.dataset(files).to_table(
        columns=["episode_index", "frame_index", camera_key], filter=pa_ds.field("frame_index") == 0)
    rows = sorted(zip(table.column("episode_index").to_pylist(), table.column(camera_key).to_pylist()))
    return [(f"{Path(root).name}_episode_{episode:06d}", image["bytes"]) for episode, image in rows]


def draw_overlay(image: np.ndarray, rows: list[dict]) -> np.ndarray:
    out = image.copy()
    height, width = out.shape[:2]
    for row in rows:
        centre = (int(row["x"] * width), int(row["y"] * height))
        cv2.circle(out, centre, 9, (0, 200, 0), 2)
        cv2.putText(out, str(int(row["sequence"][-6:])), (centre[0] + 11, centre[1] - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 120, 0), 1, cv2.LINE_AA)
    return out


def locate_all(sources, detector, target: str) -> tuple[list[dict], np.ndarray | None]:
    """Run the detector on (name, image bytes) pairs; returns the rows and the first decoded frame."""
    rows: list[dict] = []
    base_image = None
    for name, data in sources:
        image = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
        ok, jpeg = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, 90])
        found = detector.locate(jpeg.tobytes(), target)
        if found is None:
            print(f"  {name}: {target} not found, skipped")
            continue
        if base_image is None:
            base_image = image
        rows.append({"sequence": name, "x": found["x"], "y": found["y"], "confidence": found["confidence"]})
        print(f"  {name}: x={found['x']:.3f} y={found['y']:.3f} conf={found['confidence']:.2f}")
    return rows, base_image


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("skill", help="skill id from skills.yaml")
    parser.add_argument("--dataset", type=Path, help="local LeRobot v3 dataset directory; skips Mosaico")
    parser.add_argument("--host", default=os.environ.get("MOSAICO_HOST", "localhost"))
    parser.add_argument("--port", type=int, default=int(os.environ.get("MOSAICO_PORT", "6726")))
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_COVERAGE_DIR)
    args = parser.parse_args()

    skill = load_registry()[args.skill]
    if not skill.target:
        print(f"{skill.id} has no target", file=sys.stderr)
        return 2

    detector = DefaultDetector()
    if args.dataset:
        sources = first_frames_from_dataset(args.dataset)
        print(f"{len(sources)} episodes in {args.dataset} for {skill.dataset}")
        # Coverage is keyed by the skill's dataset name, whatever the local directory is called.
        sources = [(f"{skill.dataset}_episode_{n[-6:]}", data) for n, data in sources]
        rows, base_image = locate_all(sources, detector, skill.target)
        total = len(sources)
    else:
        from mosaicolabs import MosaicoClient

        with MosaicoClient.connect(host=args.host, port=args.port) as client:
            names = sorted(
                n for n in client.list_sequences()
                if (m := EPISODE_RE.match(n)) and m.group("base") == skill.dataset
            )
            print(f"{len(names)} demo sequences for {skill.dataset}")
            rows, base_image = locate_all(((n, first_frame(client, n)) for n in names), detector, skill.target)
            total = len(names)

    if not rows:
        print("no positions found; nothing written", file=sys.stderr)
        return 1
    json_path = write_coverage(skill.dataset, rows, args.out_dir)
    png_path = json_path.with_suffix(".png")
    cv2.imwrite(str(png_path), draw_overlay(base_image, rows))
    print(f"wrote {json_path} ({len(rows)} of {total} demos) and {png_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
