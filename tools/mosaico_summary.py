"""Summarise a team's sequences in Mosaico: episodes per task, durations, sizes, tags.

This is the read path the voice agent's `query_mosaico` tool will reuse
("how many tower demos do we have?", "how long was the last run?").

Usage:
    uv run python tools/mosaico_summary.py [--prefix claudeo_bisio] [--json]
Connection: MOSAICO_HOST / MOSAICO_PORT from the environment (.env), default localhost:6726.
"""

from __future__ import annotations

import argparse
import json
import os
import re
from collections import defaultdict

from mosaicolabs import MosaicoClient

EP_RE = re.compile(r"^(?P<base>.+)_episode_(?P<idx>\d{6})$")


def summarise(client: MosaicoClient, prefix: str) -> dict:
    groups: dict[str, list[dict]] = defaultdict(list)
    for name in client.list_sequences():
        if not name.startswith(prefix):
            continue
        s = client.sequence_handler(name)
        if s is None:
            continue
        m = EP_RE.match(name)
        base = m.group("base") if m else name
        meta = {k: v for k, v in s.user_metadata.items() if k != "_lerobot_"}
        lr = s.user_metadata.get("_lerobot_", {}).get("episode", {})
        dur = ((s.timestamp_ns_max or 0) - (s.timestamp_ns_min or 0)) / 1e9
        groups[base].append(
            {
                "sequence": name,
                "episode": int(m.group("idx")) if m else None,
                "duration_s": round(dur, 2),
                "frames": lr.get("length"),
                "tasks": lr.get("tasks"),
                "size_mb": round(s.total_size_bytes / 1e6, 1),
                "topics": s.topics,
                "metadata": meta,
            }
        )
    out = {}
    for base, eps in sorted(groups.items()):
        eps.sort(key=lambda e: (e["episode"] is None, e["episode"]))
        durs = [e["duration_s"] for e in eps]
        out[base] = {
            "episodes": len(eps),
            "total_s": round(sum(durs), 1),
            "mean_s": round(sum(durs) / len(durs), 2),
            "size_mb": round(sum(e["size_mb"] for e in eps), 1),
            "tasks": sorted({t for e in eps for t in (e["tasks"] or [])}),
            "metadata": eps[0]["metadata"],
            "items": eps,
        }
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--prefix", default=os.environ.get("TEAM", "claudeo_bisio"))
    ap.add_argument("--json", action="store_true", help="full JSON (per-episode) instead of a table")
    args = ap.parse_args()
    host = os.environ.get("MOSAICO_HOST", "localhost")
    port = int(os.environ.get("MOSAICO_PORT", "6726"))
    with MosaicoClient.connect(host=host, port=port) as client:
        out = summarise(client, args.prefix)
    if args.json:
        print(json.dumps(out, indent=2, default=str))
        return
    if not out:
        print(f"no sequences starting with {args.prefix!r} on {host}:{port}")
        return
    print(f"{'dataset':45s} {'eps':>4s} {'total_s':>8s} {'mean_s':>7s} {'MB':>8s}  task")
    for base, g in out.items():
        print(f"{base:45s} {g['episodes']:4d} {g['total_s']:8.1f} {g['mean_s']:7.2f} {g['size_mb']:8.1f}  {'; '.join(g['tasks'])}")


if __name__ == "__main__":
    main()
