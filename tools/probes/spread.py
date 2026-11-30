"""Per episode: first camera frame + action pose at gripper close. Prints grasp spread, saves a contact sheet."""
import os
import sys, numpy as np
from PIL import Image, ImageDraw
from mosaicolabs import MosaicoClient
prefix, out = sys.argv[1], sys.argv[2]
rows, tiles = [], []
with MosaicoClient.connect(host=os.environ["MOSAICO_HOST"], port=6726) as c:
    names = sorted(n for n in c.list_sequences() if n.startswith(prefix + "_episode_"))
    for n in names:
        h = c.sequence_handler(n)
        th = h.get_topic_handler("/timeseries")
        a = np.array([m.data.raw_data["action"] for m in th.get_data_streamer()])
        # grasp = first time the gripper closes after opening: max opening, then the minimum after it
        k_open = int(a[:, 5].argmax()); k = k_open + int(a[k_open:, 5].argmin())
        rows.append((n, *a[k, :4], a[:, 5].max()))
        cam = next(t for t in h.topics if t.endswith(("/top", "/front")))
        ih = h.get_topic_handler(cam)
        im = next(iter(ih.get_data_streamer())).data.to_image().convert("RGB").resize((200, 150))
        ImageDraw.Draw(im).text((3, 3), n[-3:], fill="black"); tiles.append(im)
        h.close()
r = np.array([x[1:] for x in rows], dtype=float)
for x in rows: print(x[0][-6:], np.round(x[1:], 1))
print("grasp pan/lift/elbow/wflex mean", r[:, :4].mean(0).round(1), "std", r[:, :4].std(0).round(1), "pan range", r[:, 0].min().round(1), r[:, 0].max().round(1))
C = 10; G = Image.new("RGB", (C * 200, 150 * ((len(tiles) + C - 1) // C)), "white")
for i, t in enumerate(tiles): G.paste(t, ((i % C) * 200, (i // C) * 150))
G.save(out)
