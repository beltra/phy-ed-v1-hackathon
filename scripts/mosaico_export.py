#!/usr/bin/env python
"""Export cube-stacking demos from the event Mosaico server into local LeRobot v3 datasets.

Read only against Mosaico. One sequence is one episode; one dataset is written per group
(sequence name without the _episode_NNNNNN suffix). Re-runnable: finished episodes are
tracked in <out>/_state/<group>.done and skipped.

  mosaico_export.py --plan            print the selected groups and exit
  mosaico_export.py --workers 8       export (resumes)

A sequence is exported only when every topic reports locked=True: the SDK documents a
finalized session as locked, and a session still being written is not.
"""

import argparse
import ast
import collections
import concurrent.futures as cf
import io
import os
import multiprocessing as mp
import re
import shutil
import sys
import time
import traceback
from pathlib import Path

import numpy as np

HOST = os.environ.get("MOSAICO_HOST", "localhost")
PORT = 6726
WIDTH, HEIGHT = 640, 480
JOINTS = [
    "shoulder_pan.pos", "shoulder_lift.pos", "elbow_flex.pos",
    "wrist_flex.pos", "wrist_roll.pos", "gripper.pos",
]
INCLUDE = ("stack", "cube_tower", "cube_top", "impila", "pickboth_tower", "picktower")
FEATURES = {
    "action": {"dtype": "float32", "shape": (6,), "names": JOINTS},
    "observation.state": {"dtype": "float32", "shape": (6,), "names": JOINTS},
    "observation.images.top": {
        "dtype": "image", "shape": (HEIGHT, WIDTH, 3), "names": ["height", "width", "channels"]},
    "observation.images.wrist": {
        "dtype": "image", "shape": (HEIGHT, WIDTH, 3), "names": ["height", "width", "channels"]},
}


def log(out, msg):
    line = f"{time.strftime('%H:%M:%S')} {msg}"
    print(line, flush=True)


def connect():
    from mosaicolabs import MosaicoClient
    return MosaicoClient.connect(host=HOST, port=PORT, api_key=None)


def group_of(name):
    return re.sub(r"_episode_\d+$", "", name)


def camera_of(topic):
    if topic == "/timeseries":
        return None
    return "wrist" if "wrist" in topic else "top"


def lerobot_meta(handler):
    md = handler.user_metadata.get("_lerobot_")
    if isinstance(md, str):
        md = ast.literal_eval(md)
    return md


def probe_episode(client, name):
    """Cheap per-sequence facts from the handler; no data streamed."""
    h = client.sequence_handler(name)
    md = lerobot_meta(h)
    locked = all(h.get_topic_handler(t).locked for t in h.topics)
    return {
        "topics": list(h.topics),
        "locked": locked,
        "fps": md["info"]["fps"],
        "length": md["episode"]["length"],
        "tasks": md["episode"].get("tasks"),
    }


def plan_worker(group, names):
    c = connect()
    p = probe_episode(c, names[0])
    cams = sorted(camera_of(t) for t in p["topics"] if camera_of(t))
    p.update(group=group, n=len(names), cams=cams)
    return p


def select_groups(names):
    groups = collections.defaultdict(list)
    for n in names:
        groups[group_of(n)].append(n)
    keep = {}
    for g, eps in groups.items():
        if not any(k in g for k in INCLUDE):
            continue
        if "push" in g or g.startswith("claudeo_bisio_") or "training" in g:
            continue
        if g == "Fun-Cats-East_stack_test" or len(eps) < 2:
            continue
        keep[g] = sorted(eps)
    return keep


def build_plan(client_names):
    keep = select_groups(client_names)
    rows, dropped = [], []
    with cf.ProcessPoolExecutor(8, mp_context=mp.get_context("spawn")) as ex:
        futs = {ex.submit(plan_worker, g, eps): g for g, eps in keep.items()}
        for f in cf.as_completed(futs):
            g = futs[f]
            try:
                rows.append(f.result())
            except Exception as e:
                dropped.append((g, f"probe failed: {e!r}"))
    final = []
    for r in sorted(rows, key=lambda r: r["group"]):
        task = " | ".join(r["tasks"] or [])
        if "push" in task.lower():
            dropped.append((r["group"], f"task mentions push: {task}"))
        elif r["fps"] != 30:
            dropped.append((r["group"], f"fps={r['fps']}"))
        elif r["cams"] != ["top", "wrist"]:
            dropped.append((r["group"], f"cameras={r['cams']}"))
        else:
            final.append(r)
    return final, dropped, keep


def state_path(out, group):
    return out / "_state" / f"{group}.done"


def read_done(out, group):
    p = state_path(out, group)
    return set(p.read_text().split()) if p.exists() else set()


def decode(raw, size_counter):
    from PIL import Image
    im = Image.open(io.BytesIO(bytes(raw))).convert("RGB")
    if im.size != (WIDTH, HEIGHT):
        size_counter[f"{im.size[0]}x{im.size[1]}"] += 1
        im = im.resize((WIDTH, HEIGHT), Image.BILINEAR)
    return np.asarray(im)


def fetch_episode(client, name):
    h = client.sequence_handler(name)
    ts = [(m.timestamp_ns, m.data.raw_data) for m in h.get_topic_handler("/timeseries").get_data_streamer()]
    imgs = {}
    for t in h.topics:
        cam = camera_of(t)
        if cam:
            imgs[cam] = [(m.timestamp_ns, m.data.data) for m in h.get_topic_handler(t).get_data_streamer()]
    return ts, imgs


def export_group(out_s, group, names):
    out = Path(out_s)
    root = out / group
    done = read_done(out, group)
    stats = {"group": group, "added": 0, "frames": 0, "skipped": [], "resized": {}, "img_ratio": []}
    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    client = connect()
    todo = [n for n in names if n not in done]
    if not todo:
        return stats
    ds = None
    if root.exists():
        try:
            ds = LeRobotDataset.resume(f"local/{group}", root=root, image_writer_threads=0)
            if ds.meta.total_episodes != len(done):
                raise RuntimeError(f"episodes {ds.meta.total_episodes} != done {len(done)}")
        except Exception as e:
            log(out, f"{group}: cannot resume ({e!r}); restarting group")
            ds = None
            shutil.rmtree(root)
            done = set()
            state_path(out, group).unlink(missing_ok=True)
    if ds is None:
        root.parent.mkdir(parents=True, exist_ok=True)
        ds = LeRobotDataset.create(
            repo_id=f"local/{group}", root=root, fps=30, robot_type="so_follower",
            features=FEATURES, use_videos=False, image_writer_threads=0)
    sizes = collections.Counter()
    state_path(out, group).parent.mkdir(parents=True, exist_ok=True)
    for name in names:
        if name in done:
            continue
        t0 = time.time()
        try:
            p = probe_episode(client, name)
            if not p["locked"]:
                stats["skipped"].append((name, "not finalized (locked=False)"))
                continue
            if p["fps"] != 30:
                stats["skipped"].append((name, f"fps={p['fps']}"))
                continue
            ts, imgs = fetch_episode(client, name)
            if not ts or set(imgs) != {"top", "wrist"} or not all(imgs.values()):
                stats["skipped"].append((name, "missing timeseries or camera data"))
                continue
            ts_ns = np.array([t for t, _ in ts])
            idx = {}
            for cam, lst in imgs.items():
                im_ns = np.array([t for t, _ in lst])
                idx[cam] = np.clip(np.searchsorted(im_ns, ts_ns, side="right") - 1, 0, len(lst) - 1)
                stats["img_ratio"].append(len(lst) / len(ts))
            for i, (_, row) in enumerate(ts):
                ds.add_frame({
                    "action": np.asarray(row["action"], dtype=np.float32),
                    "observation.state": np.asarray(row["observation"]["state"], dtype=np.float32),
                    "observation.images.top": decode(imgs["top"][idx["top"][i]][1], sizes),
                    "observation.images.wrist": decode(imgs["wrist"][idx["wrist"][i]][1], sizes),
                    "task": row["task"],
                })
            ds.save_episode()
            with open(state_path(out, group), "a") as f:
                f.write(name + "\n")
            stats["added"] += 1
            stats["frames"] += len(ts)
            log(out, f"{group}: {name} {len(ts)} frames {time.time() - t0:.1f}s")
        except Exception:
            ds.clear_episode_buffer()
            stats["skipped"].append((name, traceback.format_exc(limit=2)))
            log(out, f"{group}: {name} FAILED {traceback.format_exc(limit=2)}")
    ds.finalize()
    stats["resized"] = dict(sizes)
    return stats


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/mosaico_export")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--plan", action="store_true")
    ap.add_argument("--only", default=None, help="regex on group name")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    names = connect().list_sequences()
    final, dropped, keep = build_plan(names)
    if args.only:
        final = [r for r in final if re.search(args.only, r["group"])]
    log(out, f"{len(names)} sequences on server; {len(final)} groups selected")
    for r in final:
        log(out, f"GROUP {r['group']} eps={r['n']} fps={r['fps']} len0={r['length']} task={r['tasks']}")
    for g, why in dropped:
        log(out, f"DROPPED {g}: {why}")
    if args.plan:
        return

    t0 = time.time()
    final.sort(key=lambda r: -r["n"])
    results = []
    failed = 0
    with cf.ProcessPoolExecutor(args.workers, mp_context=mp.get_context("spawn")) as ex:
        futs = {ex.submit(export_group, str(out), r["group"], keep[r["group"]]): r["group"] for r in final}
        for f in cf.as_completed(futs):
            g = futs[f]
            try:
                s = f.result()
                results.append(s)
                log(out, f"DONE {g}: +{s['added']} eps +{s['frames']} frames skipped={len(s['skipped'])} "
                         f"resized={s['resized']}")
            except Exception:
                failed += 1
                log(out, f"GROUP FAILED {g}: {traceback.format_exc(limit=3)}")
    ratios = [x for s in results for x in s["img_ratio"]]
    if ratios:
        log(out, f"image/timeseries message ratio: min {min(ratios):.3f} mean {np.mean(ratios):.3f} "
                 f"max {max(ratios):.3f}")
    for s in results:
        for n, why in s["skipped"]:
            log(out, f"SKIPPED {n}: {why}")
    log(out, f"{failed} groups failed" if failed else "no group failed")
    log(out, f"ALL DONE in {time.time() - t0:.0f}s, {sum(s['added'] for s in results)} episodes added")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
