"""Build the demo coverage map of a skill from Mosaico.

For every demo sequence `<skill.dataset>_episode_NNNNNN` it reads the first top-camera frame
from Mosaico (topic /observation/images/top, stored as CompressedImage PNG by the LeRobot
bridge), locates the skill's target and writes data/coverage/<dataset>.json plus an overlay
data/coverage/<dataset>.png with all start positions on the first demo's frame.

    uv run python scripts/build_coverage.py pick_place_reindeer

When the sequences are not in Mosaico yet, build the same files from a local LeRobot v3
dataset (first frame of every episode, video=false recordings):

    uv run python scripts/build_coverage.py pick_place_santa --dataset ~/mosaico/data/claudeo_bisio_pick_santa_t2

Cube skills (target "cubes") record every cube of the first frame, so one demo contributes several
points. Select the stacking demos of the mixed cube dataset and name the file after the skill's
dataset:

    uv run python scripts/build_coverage.py stack_tower --dataset ~/mosaico/data/claudeo_bisio_cube_tower_push \
        --episodes even --min-episode 8
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import cv2
import numpy as np
import pyarrow.dataset as pa_ds
import pyarrow.parquet as pq

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from brain.cube_detector import CubeDetector  # noqa: E402
from brain.detector import DefaultDetector  # noqa: E402
from brain.feasibility import CUBE_TARGETS, DEFAULT_COVERAGE_DIR, write_coverage  # noqa: E402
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
    # A dataset being recorded into has a file without a parquet footer yet; skip it.
    readable = []
    for f in files:
        try:
            pq.ParquetFile(f)
            readable.append(f)
        except (OSError, ValueError) as exc:
            print(f"skipping unreadable {f.name}: {exc}")
    files = readable
    if not files:
        raise RuntimeError(f"no data/chunk-*/file-*.parquet under {root}")
    table = pa_ds.dataset(files).to_table(
        columns=["episode_index", "frame_index", camera_key], filter=pa_ds.field("frame_index") == 0)
    rows = sorted(zip(table.column("episode_index").to_pylist(), table.column(camera_key).to_pylist()))
    return [(f"{Path(root).name}_episode_{episode:06d}", image["bytes"]) for episode, image in rows]


def draw_overlay(image: np.ndarray, rows: list[dict]) -> np.ndarray:
    out = image.copy()
    height, width = out.shape[:2]
    labelled = len({r["sequence"] for r in rows}) == len(rows)
    for row in rows:
        centre = (int(row["x"] * width), int(row["y"] * height))
        if not labelled:
            cv2.circle(out, centre, 5, (0, 200, 0), -1)
            continue
        cv2.circle(out, centre, 9, (0, 200, 0), 2)
        cv2.putText(out, str(int(row["sequence"][-6:])), (centre[0] + 11, centre[1] - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 120, 0), 1, cv2.LINE_AA)
    return out


def episode_wanted(name: str, parity: str, min_episode: int, max_episode: int | None) -> bool:
    n = int(name[-6:])
    if parity == "even" and n % 2 or parity == "odd" and n % 2 == 0:
        return False
    return n >= min_episode and (max_episode is None or n <= max_episode)


def locate_all(sources, detector, target: str) -> tuple[list[dict], np.ndarray | None]:
    """Run the detector on (name, image bytes) pairs; returns the rows and the first decoded frame."""
    rows: list[dict] = []
    base_image = None
    for name, data in sources:
        image = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
        ok, jpeg = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, 90])
        if target in CUBE_TARGETS:
            all_found = detector.locate_all(jpeg.tobytes())
        else:
            single = detector.locate(jpeg.tobytes(), target)
            all_found = [single] if single else []
        if not all_found:
            print(f"  {name}: {target} not found, skipped")
            continue
        if base_image is None:
            base_image = image
        for found in all_found:
            rows.append({"sequence": name, "x": found["x"], "y": found["y"], "confidence": found["confidence"]})
        print(f"  {name}: " + " ".join(f"({f['x']:.3f},{f['y']:.3f})" for f in all_found))
    return rows, base_image


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("skill", help="skill id from skills.yaml")
    parser.add_argument("--dataset", type=Path, help="local LeRobot v3 dataset directory; skips Mosaico")
    parser.add_argument("--host", default=os.environ.get("MOSAICO_HOST", "localhost"))
    parser.add_argument("--port", type=int, default=int(os.environ.get("MOSAICO_PORT", "6726")))
    parser.add_argument("--episodes", choices=("all", "even", "odd"), default="all", help="keep only these episode parities")
    parser.add_argument("--min-episode", type=int, default=0)
    parser.add_argument("--max-episode", type=int)
    parser.add_argument("--out-name", help="coverage file name (default: the skill's dataset)")
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_COVERAGE_DIR)
    args = parser.parse_args()

    skill = load_registry()[args.skill]
    if not skill.target:
        print(f"{skill.id} has no target", file=sys.stderr)
        return 2

    detector = CubeDetector() if skill.target in CUBE_TARGETS else DefaultDetector()
    out_name = args.out_name or skill.dataset
    if args.dataset:
        sources = [(n, d) for n, d in first_frames_from_dataset(args.dataset)
                   if episode_wanted(n, args.episodes, args.min_episode, args.max_episode)]
        print(f"{len(sources)} episodes in {args.dataset} for {skill.dataset}")
        # Coverage is keyed by the skill's dataset name, whatever the local directory is called.
        sources = [(f"{out_name}_episode_{n[-6:]}", data) for n, data in sources]
        rows, base_image = locate_all(sources, detector, skill.target)
        total = len(sources)
    else:
        from mosaicolabs import MosaicoClient

        with MosaicoClient.connect(host=args.host, port=args.port) as client:
            names = sorted(
                n for n in client.list_sequences()
                if (m := EPISODE_RE.match(n)) and m.group("base") == skill.dataset
                and episode_wanted(n, args.episodes, args.min_episode, args.max_episode)
            )
            print(f"{len(names)} demo sequences for {skill.dataset}")
            rows, base_image = locate_all(((n, first_frame(client, n)) for n in names), detector, skill.target)
            total = len(names)

    if not rows:
        print("no positions found; nothing written", file=sys.stderr)
        return 1
    json_path = write_coverage(out_name, rows, args.out_dir)
    png_path = json_path.with_suffix(".png")
    cv2.imwrite(str(png_path), draw_overlay(base_image, rows))
    print(f"wrote {json_path} ({len(rows)} points from {len({r["sequence"] for r in rows})} of {total} demos) and {png_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
