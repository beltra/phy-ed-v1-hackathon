# Feasibility ("the reindeer is further left than any of my demos")

`brain/feasibility.py` compares the target's current position in the top camera with the
start positions of the demos. Coverage comes from Mosaico: `scripts/build_coverage.py`
reads the first `/observation/images/top` frame of each demo sequence (a `CompressedImage`
holding PNG bytes, verified on the local stack) with the SDK topic data streamer, locates the
target with the detector and writes `data/coverage/<dataset>.json` (`[{sequence, x, y,
confidence}]`) and an overlay `data/coverage/<dataset>.png`. A sidecar file is needed because
Mosaico metadata cannot be changed after ingest.

    uv run python scripts/build_coverage.py pick_place_reindeer

## API

`FeasibilityChecker(frames, detector, coverage_dir=REPO_ROOT/"data/coverage")`

- `coverage(skill)` -> `{ok, skill, target, demo_positions: [{x, y, sequence}]}` (`ok: false` and `error` without a file).
- `check(skill)` -> `{ok, skill, target, verdict, position: {x, y} | null, nearest_demo_distance,
  inside_demo_area, direction, demo_count, summary, frame_path}`; `verdict` is `familiar`,
  `edge`, `unfamiliar` or `unknown` (target not found, no coverage, no target, camera or detector error).
- `skill` is a `brain.registry.Skill` (or anything with `id`, `target`, `dataset`).

## Detector comparison

10 demo first frames (640x480), judged by drawing the box on each frame and looking at it.
Latency: this laptop, 24 CPU threads (the machine was also busy), RTX GPU with ~3.5 GB already in use.

| detector | correct | wrong | missed | latency CPU | latency GPU | download |
|---|---|---|---|---|---|---|
| HSV colour blobs (`ColourBlobDetector`) | 9 | 0 | 1 (reindeer under a hand) | ~1 ms | n/a | none |
| OWLv2 base (`google/owlv2-base-patch16-ensemble`, 155M params) | 8 | 2 (snowman picked) | 0 | 4.3-17.5 s | 0.27-0.39 s (first call 2.2 s) | ~600 MB (inferred from model size; the HF cache listing showed only symlinks) |

Not evaluated: YOLO-World (`ultralytics` would replace `opencv-python-headless` with
`opencv-python` and needs a CLIP download), OWL-ViT v1.

**Chosen: colour blobs** for the reindeer: more accurate on these frames, 4 orders of magnitude
faster, no model. Its error mode is a miss (None -> verdict `unknown`), not a wrong position.
The profile is tuned on these 10 frames, so 9/10 is not a held-out figure. Santa's face has the
same brown-pink hue as the reindeer; blobs with strongly red pixels nearby are rejected.
`DefaultDetector` falls back to OWLv2 for targets without a profile (snowman, Santa); that path
is only run, not tuned, and `transformers` is a new dependency.

## Thresholds (`brain/feasibility.py`)

Distances are in image-height units (x scaled by 640/480). Nearest = nearest demo start.

| verdict | rule |
|---|---|
| familiar | nearest <= 0.10 |
| unfamiliar | outside the convex hull of demo starts and nearest > 0.18 |
| edge | anything else (inside the hull but in a gap, or just outside it) |
| unknown | no coverage, target not found, error |

`direction` compares the position with the demo bounding box (margin 0.02): "further left
than any demo", "further right and up than any demo", ... or "within the area the demos
covered". Left, right, up, down are as seen in the camera image.

## Sample output (reindeer, 9 demo starts, x 0.25-0.65, y 0.14-0.82)

Demo 9's own frame: `familiar`, nearest 0.0. A fixed detector output at (0.10, 0.50):
`unfamiliar`, nearest 0.21, `direction: "further left than any demo"`, summary "The reindeer
is further left than any demo. I may not manage, but I can try."

## UNKNOWN

- Whether the thresholds predict policy failure: they are judgement calls from 9 points; no
  rollout was measured against distance to a demo.
- Held-out detector accuracy; behaviour under other lighting, a moved camera, a hand or the
  arm over the object (the arm is orange and was excluded only by area and darkness).
- Demo 6 has no coverage point (hand over the reindeer in its first frame), so coverage
  has 9 of 10 demos.
- Only the first frame's position is used; the object may be moved by the operator later in an episode (not checked).
- OWLv2 snowman/Santa accuracy, and the real download size.
- Behaviour on the event's shared Mosaico server.
