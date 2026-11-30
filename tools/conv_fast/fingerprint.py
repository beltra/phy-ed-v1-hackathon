"""Fingerprint a LeRobot image dataset: hash of non-image columns per data file plus small
thumbnails (area-averaged 80x60) of every STEP-th frame per camera, saved to an .npz."""
import hashlib
import io
import sys
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
from PIL import Image

STEP = 500
root, out = Path(sys.argv[1]), sys.argv[2]
res = {}
for f in sorted((root / "data").rglob("*.parquet")):
    t = pq.read_table(f)
    cams = [c for c in t.column_names if c.startswith("observation.images.")]
    light = t.drop(cams)
    h = hashlib.sha256()
    for c in sorted(light.column_names):
        h.update(c.encode())
        h.update(repr(light[c].to_pylist()).encode())
    res[f"hash/{f.name}"] = np.frombuffer(h.digest(), np.uint8)
    idx = np.asarray(t["index"])
    for cam in cams:
        for r in np.flatnonzero(idx % STEP == 0):
            im = Image.open(io.BytesIO(t[cam][int(r)].as_py()["bytes"])).convert("RGB").resize((80, 60), Image.BOX)
            res[f"thumb/{cam}/{idx[r]}"] = np.asarray(im, np.float32)
np.savez_compressed(out, **res)
print(len(res), "entries")
