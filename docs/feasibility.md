# Feasibility ("the reindeer is further left than any of my demos")

`brain/feasibility.py` compares the target's current position in the top camera with the
start positions of the demos. Coverage comes from Mosaico: `scripts/build_coverage.py`
reads the first `/observation/images/top` frame of each demo sequence (a `CompressedImage`
holding PNG bytes, verified on the local stack) with the SDK topic data streamer, locates the
target with the detector and writes `data/coverage/<dataset>.json` (`[{sequence, x, y,
confidence}]`) and an overlay `data/coverage/<dataset>.png`. A sidecar file is needed because
Mosaico metadata cannot be changed after ingest.

    uv run python scripts/build_coverage.py pick_place_reindeer

Before the sequences are in Mosaico, `--dataset DIR` builds the same files from a local LeRobot v3
dataset (frame 0 of every episode, column `observation.images.top`); the coverage name is still the
skill's `dataset` from `skills.yaml`:

    uv run python scripts/build_coverage.py pick_place_santa --dataset ~/mosaico/data/claudeo_bisio_pick_santa_t2
    uv run python scripts/build_coverage.py pick_place_snowman --dataset ~/mosaico/data/claudeo_bisio_pick_snowman_t2

Built from the `_t2` data: santa 28 of 30 demos (no santa visible in episodes 21 and 22), snowman 27
of 32 (episodes 25, 26 and 29 fuse the snowman with santa or the box, 30 has no figurine, 21 is a hand
carrying it); overlays in `data/coverage/claudeo_bisio_pick_{santa,snowman}_t2.png`. Santa moves in
these demos; only its position in the first frame is stored.

## API

`FeasibilityChecker(frames, detector, coverage_dir=REPO_ROOT/"data/coverage")`

- `coverage(skill)` -> `{ok, skill, target, demo_positions: [{x, y, sequence}]}` (`ok: false` and `error` without a file).
- `check(skill)` -> `{ok, skill, target, verdict, position: {x, y} | null, nearest_demo_distance,
  inside_demo_area, direction, demo_count, summary, frame_path}`; `verdict` is `familiar`,
  `edge`, `unfamiliar` or `unknown` (target not found, no coverage, no target, camera or detector error).
- `skill` is a `brain.registry.Skill` (or anything with `id`, `target`, `dataset`).

## Detector on the new table

`DefaultDetector` uses `FigurineDetector` (`brain/detector.py`) for reindeer, santa and snowman.
Method:

1. Half-resolution frame, per-frame white balance (the table median becomes neutral).
2. Local background = median blur of the Lab image (window wider than any figurine); pixels that
   differ from it by more than 22 (a and b weighted 1.5) are foreground. A colourless darkening
   (cast shadow) is not counted, very dark pixels are.
3. Large saturated orange (arm) and red (box) regions are cut out before labelling connected
   components, so a figurine next to them is not fused into an oversized blob. Blobs are dropped
   when they are smaller than 400 px or larger than 4500 px (full resolution), when more than 45%
   of their surrounding ring lies in the cut regions (slivers left over from the arm), when more than
   45% of their pixels are bright orange, or when they are a sliver or wedge against the left border
   (table edge).
4. Each remaining blob gets 27 features (hue histogram of saturated pixels, white / grey / dark /
   arm fractions, brightness statistics, upper-half dark and lower-half white fractions, log area,
   fill ratio, log aspect, ring fraction) and a one-hidden-layer tanh classifier (24 units) scores
   it as reindeer, santa, snowman or other. `locate(jpeg, target)` returns the blob with the highest
   probability for the target if it is at least `min_confidence = 0.6`, else `None`. The confidence
   is that probability; it is not calibrated.
5. The model is `brain/figurine_model.json` (8 KB), fitted by `scripts/train_figurine_detector.py`
   from `data/detector_eval/labels.json` with 7 variants per frame (original, three lighting
   variants, mirror, two washed-out hue-shifted variants). The segmentation of one frame is cached,
   so the second target on the same frame costs nothing.

Labels: first frame and the frame 10% into every episode of `claudeo_bisio_pick_santa_t2` (30
episodes), `claudeo_bisio_pick_snowman_t2` (32), plus 6+1 frames from each of the two reindeer rollout
episodes and the live frame `logs/frames/20261128_081920_491.jpg`: 141 frames. The boxes were proposed
from the segmentation and a rough classifier, then every frame was rendered with its boxes and
looked at (15 contact sheets); wrong boxes and classes were corrected, and the 7 cases the
segmentation cannot isolate (figurine fused with another figurine, the box or the arm) were boxed
by hand on zoomed crops with pixel rulers. Boxes that are ambiguous (partly out of frame, held in a
hand, covered by the arm) are `ignore` boxes: not used for training, not counted in the evaluation.
`data/` is git-ignored, so frames and labels stay local: regenerate frames with
`scripts/extract_eval_frames.py`.

Reproduce (about 2 minutes on this laptop):

    uv run python scripts/train_figurine_detector.py --split even --out /tmp/m_even.json
    uv run python scripts/eval_detector.py --group heldout --model /tmp/m_even.json
    uv run python scripts/train_figurine_detector.py --split odd --out /tmp/m_odd.json
    uv run python scripts/eval_detector.py --group heldout_even --model /tmp/m_odd.json

### Held-out results (split by episode)

Two folds: train on even episodes and test on odd ones (62 frames, 31 episodes), then the reverse
(62 frames). A detection is *correct* when its centre is inside the labelled box of that target,
*wrong* otherwise; a target absent from the frame makes any detection wrong. Counts are
(frame, target) pairs pooled over both folds (2 frames per episode, so they are not independent).

| target | visible | old ColourBlobDetector: correct / wrong | precision | recall | new: correct / wrong | precision | recall |
|---|---|---|---|---|---|---|---|
| reindeer | 82 | 54 / 65 | 45% | 66% | 82 / 0 | 100% | 100% |
| santa | 91 | no profile, never fires | n/a | 0% | 86 / 0 | 100% | 95% |
| snowman | 111 | no profile, never fires | n/a | 0% | 102 / 0 | 100% | 92% |

Per fold (train even / test odd; train odd / test even): reindeer 40/40 and 42/42, santa 42/45 and
44/46, snowman 48/55 and 54/56 correct out of visible, no wrong detection in either fold.
The old detector's 65 wrong detections all lie on the right part of the image (centre x > 450 px), where
the arm is, not on another figurine. Misses of the new detector (checked per frame): snowman with no
usable blob because it is fused with santa or the red box (episodes 25, 26, 29 of the snowman set) or
sits against the arm (snowman set 21; santa set 17, frame 53), santa next to the arm (snowman set 23,
frame 44), and two santa frames scored 0.55-0.59 (santa set 2). The centre error against the
labelled box centres is 1 px (reindeer, santa) and 5-6 px (snowman, whose pale body is mostly not
segmented, so the blob box covers hat and scarf); it is not an independent measure because most
labelled boxes come from the same segmentation. Sensitivity to `min_confidence` on the same folds:
the probabilities are near 0 or 1, so 0.5 and 0.7 change at most 2 of 400 pairs 0.7 loses 2 santa detections; 0.5 changes nothing); 0.6 was fixed before looking.

### Other camera view (rollout and live frames)

The rollout episodes and the live frame were recorded from a different camera pose with a blue-white
cast and (live) an over-exposed table. Model trained on everything except `pipetest` and `live`,
tested on those 9 frames: reindeer 7/9, santa 8/9, snowman 7/9 correct, 0 wrong. Model trained on the
`*_t2` episodes only, tested on the 17 rollout and live frames: santa 15/16, snowman 15/17,
reindeer 2/17 (one wrong). So a new view needs a few labelled frames of it before the reindeer is
reliable. The live frame on its own, with that frame left out of training: reindeer and santa found,
snowman missed (no wrong detection). The shipped model includes the live frame in training, so
the check below on it is not held-out.

The 47 other live frames from this morning (`logs/frames/20261128_08*`, the `*_t2` view with the arm
in various poses) were run through the shipped detector and looked at on contact sheets, not
labelled: santa and snowman boxed on the right figurine in all 47, reindeer in the 8 frames where it
lies on the table (it is absent or in the gripper in the others).

### Latency

CPU only, this laptop (24 threads, other jobs running): median 14.2 ms per fresh 640x480 JPEG
(decode, segmentation, classification), p90 14.7 ms, max 15.2 ms over 45 frames; the second target
on the same frame 0 ms. The old `ColourBlobDetector` takes 2.7 ms.

### Old setup (side note)

The 10 first frames of `claudeo_bisio_pick_reindeer` (last night, other camera and light): old and new
detector return the same reindeer box within 2 px in 9 of 10, both miss the reindeer in a hand
(episode 6). Checked by drawing both boxes on the frames. The new detector has not been tuned on them.

### Earlier comparison with OWLv2 (old setup, 10 frames)

10 demo first frames (640x480), judged by drawing the box on each frame and looking at it.
Latency: this laptop, 24 CPU threads (the machine was also busy), RTX GPU with ~3.5 GB already in use.

| detector | correct | wrong | missed | latency CPU | latency GPU | download |
|---|---|---|---|---|---|---|
| HSV colour blobs (`ColourBlobDetector`) | 9 | 0 | 1 (reindeer under a hand) | ~1 ms | n/a | none |
| OWLv2 base (`google/owlv2-base-patch16-ensemble`, 155M params) | 8 | 2 (snowman picked) | 0 | 4.3-17.5 s | 0.27-0.39 s (first call 2.2 s) | ~600 MB (inferred from model size; the HF cache listing showed only symlinks) |

OWLv2 was not run on the new-table set: its weights are not available offline here (the Hugging Face
cache is a symlink to `/mnt/winc/ModelCache`, which is not mounted) and the metered-connection rule
forbids the download. `DefaultDetector` therefore keeps OWLv2 only as a lazy fallback for a target
outside the three figurines; it is never on the path of reindeer, santa or snowman.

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
- Detector accuracy on a camera pose, lighting or table that is not in the labelled frames: the
  rollout/live view needs labelled frames of its own (see "Other camera view"); the reindeer is the
  weakest there. A moved camera or a different lamp is the likeliest way for it to degrade, and the
  failure mode is a miss or, rarely, a swapped figurine at p >= 0.6, not a calibrated probability.
- Held-out numbers come from one table and one physical piece of each figurine; the folds are
  episodes of the same two recording sessions, so they share lamp, camera pose and operator.
- Figurines fused with the arm, the box or another figurine are not found (about 6% of santa and 8%
  of snowman frames in the folds).
- The snowman's reported box covers hat and scarf, not the pale body, so its centre is about 5 px
  high compared with a hand-drawn box; irrelevant for the coverage thresholds (0.10 image heights =
  48 px).
- OWLv2 on the new table, and its real download size (weights not available offline here).
- Old-setup coverage `claudeo_bisio_pick_reindeer.json` is from the old camera; the santa and snowman
  coverage is from the `_t2` camera. Whether the live camera pose of the event matches `_t2` is not
  established; the 47 live frames of this morning look like `_t2`, the frame `20261128_081920_491` does
  not.
- Only the first frame's position is used; santa is moved during its demos (and the operator may move
  other objects), which the coverage ignores.
- Behaviour on the event's shared Mosaico server.
