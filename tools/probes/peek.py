"""Grab start/end frames of the top/front camera from Mosaico sequences into one contact sheet."""
import os
import sys
from PIL import Image, ImageDraw
from mosaicolabs import MosaicoClient
out = sys.argv[1]; seqs = sys.argv[2:]
tiles = []
with MosaicoClient.connect(host=os.environ["MOSAICO_HOST"], port=6726) as c:
    for s in seqs:
        h = c.sequence_handler(s)
        if h is None: print("missing", s); continue
        cam = next((t for t in h.topics if t.endswith(("/top", "/front"))), None)
        th = h.get_topic_handler(cam)
        t0, t1 = th.timestamp_ns_min, th.timestamp_ns_max
        for tag, ts in [("start", t0), ("end", t1 - 200_000_000)]:
            st = th.get_data_streamer(start_timestamp_ns=ts, end_timestamp_ns=ts + 300_000_000)
            msg = next(iter(st))
            d = msg.data if hasattr(msg, "data") else msg
            im = d.to_pillow() if hasattr(d, "to_pillow") else d.to_image()
            im = im.convert("RGB").resize((320, 240))
            W = Image.new("RGB", (320, 256), "white"); W.paste(im, (0, 16))
            ImageDraw.Draw(W).text((2, 2), f"{s[-38:]} {tag} {cam}", fill="black")
            tiles.append(W)
        h.close()
G = Image.new("RGB", (640, 256 * ((len(tiles) + 1) // 2)), "white")
for i, w in enumerate(tiles): G.paste(w, ((i % 2) * 320, (i // 2) * 256))
G.save(out); print("ok", len(tiles))
