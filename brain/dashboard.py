"""Live dashboard: a stdlib HTTP server that shows what the robot is doing and why.

  GET /        the page (brain/dashboard.html)
  GET /events  Server-Sent Events: every bus event as JSON, history replayed on connect, then
               an `event: replay_end` marker; transient events (mic_level) are live only
  GET /status  brain.executor.status()
  GET /frame?path=...  a saved JPEG, only from logs/frames/
  GET /stream  MJPEG of camera_hub.latest()
  GET /camera  {has_frame, source, age_s} for the stream caption
  GET /health  {camera, voice, mosaico} readiness for the header chain
  GET /coverage?skill=ID  brain.feasibility.coverage(skill), or {ok: false}
  GET /static/...  fonts, css and js from brain/static/
  POST /control/stop, /control/ptt {on?}, /control/say {text}  localhost only

camera_hub contract: latest() -> (jpeg_bytes | None, timestamp, source) with source
"camera" | "rollout" | "none". The timestamp is read as epoch seconds (time.time());
a value below 1e9 is read as time.monotonic().

  uv run python -m brain.dashboard --demo     # mock brain, fake camera hub, looping mock plan
"""

from __future__ import annotations

import argparse
import json
import math
import os
import queue
import random
import tempfile
import threading
import time
from dataclasses import asdict
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlparse

from brain.events import Event
from brain.registry import REPO_ROOT
from brain.tools import Brain

PAGE = Path(__file__).with_name("dashboard.html")
STATIC_DIR = Path(__file__).with_name("static")
STATIC_TYPES = {
    ".css": "text/css; charset=utf-8",
    ".js": "text/javascript; charset=utf-8",
    ".ttf": "font/ttf",
    ".txt": "text/plain; charset=utf-8",
    ".svg": "image/svg+xml",
}
MJPEG_BOUNDARY = "frame"
STREAM_FPS = 20.0
STREAM_REPEAT_S = 1.0
LOCAL_HOSTS = {"127.0.0.1", "::1", "localhost"}
FRAMES_DIR = REPO_ROOT / "logs" / "frames"
KEEPALIVE_S = 10.0


def _event_json(event: Event) -> str:
    return json.dumps({**asdict(event), "speak": event.speak}, default=str)


def is_local_request(client_ip: str, origin: str | None) -> bool:
    """True when a POST comes from this machine and not from a page on another origin."""
    if client_ip not in LOCAL_HOSTS and not client_ip.startswith("::ffff:127."):
        return False
    if origin:
        host = urlparse(origin).hostname or ""
        return host in LOCAL_HOSTS
    return True


def frame_age_s(timestamp: float) -> float:
    base = time.time() if timestamp > 1e9 else time.monotonic()
    return max(0.0, base - timestamp)


class Dashboard:
    def __init__(
        self,
        brain: Brain,
        camera_hub: Any = None,
        host: str = "127.0.0.1",
        port: int = 8765,
        frames_dir: Path = FRAMES_DIR,
    ) -> None:
        self.brain = brain
        self.camera_hub = camera_hub
        self.frames_dir = frames_dir.resolve()
        self._clients: list[queue.Queue[Event]] = []
        self._clients_lock = threading.Lock()
        self._stopping = threading.Event()
        self._mosaico_ok: bool | None = None
        self._last_query: str | None = None
        brain.bus.subscribe(self._note_mosaico)
        brain.bus.subscribe(self._fan_out)
        self._server = ThreadingHTTPServer((host, port), self._handler())
        self._server.daemon_threads = True
        self._thread: threading.Thread | None = None

    @property
    def port(self) -> int:
        return self._server.server_address[1]

    def start(self) -> "Dashboard":
        self._thread = threading.Thread(target=self._server.serve_forever, name="dashboard", daemon=True)
        self._thread.start()
        return self

    def stop(self) -> None:
        self._stopping.set()
        self._server.shutdown()
        self._server.server_close()

    def _note_mosaico(self, event: Event) -> None:
        """Remember whether the last real Mosaico query worked (feasibility is camera-bound, not Mosaico)."""
        if event.data.get("tool") != "query_mosaico":
            return
        if event.kind == "tool_call":
            self._last_query = (event.data.get("params") or {}).get("query")
        elif event.kind == "tool_result" and self._last_query != "feasibility":
            result = event.data.get("result")
            if isinstance(result, dict):
                # NoMosaico answers {"available": False} instead of an ok flag.
                flag = result.get("ok", result.get("available"))
                if flag is not None:
                    self._mosaico_ok = bool(flag)

    def health(self) -> dict[str, Any]:
        return {
            "camera": self.camera_info(),
            "voice": {"connected": bool(getattr(self.brain, "voice_connected", False))},
            "mosaico": {"ok": self._mosaico_ok},
        }

    def _fan_out(self, event: Event) -> None:
        with self._clients_lock:
            for q in self._clients:
                q.put(event)

    def resolve_frame(self, raw: str) -> Path | None:
        """Map a requested path to a JPEG inside frames_dir, or None."""
        if not raw or "\0" in raw:
            return None
        p = Path(raw)
        if not p.is_absolute():
            p = REPO_ROOT / p
        try:
            p = p.resolve(strict=True)
        except (OSError, RuntimeError):
            return None
        if not p.is_relative_to(self.frames_dir) or not p.is_file():
            return None
        if p.suffix.lower() not in (".jpg", ".jpeg"):
            return None
        return p

    def resolve_static(self, raw: str) -> Path | None:
        if not raw or "\0" in raw:
            return None
        try:
            p = (STATIC_DIR / raw).resolve(strict=True)
        except (OSError, RuntimeError):
            return None
        if not p.is_relative_to(STATIC_DIR.resolve()) or not p.is_file() or p.suffix.lower() not in STATIC_TYPES:
            return None
        return p

    def camera_info(self) -> dict[str, Any]:
        if self.camera_hub is None:
            return {"has_frame": False, "source": "none", "age_s": None}
        jpeg, ts, source = self.camera_hub.latest()
        if jpeg is None:
            return {"has_frame": False, "source": source or "none", "age_s": None}
        return {"has_frame": True, "source": source, "age_s": round(frame_age_s(ts), 2)}

    def coverage(self, skill: str) -> dict[str, Any]:
        feas = getattr(self.brain, "feasibility", None)
        skill_obj = getattr(self.brain, "skills", {}).get(skill)
        if feas is None or skill_obj is None:
            return {"ok": False}
        try:
            return feas.coverage(skill_obj)
        except Exception as exc:
            return {"ok": False, "error": f"{type(exc).__name__}: {exc}"}

    def control(self, name: str, body: dict[str, Any] | None = None) -> dict[str, Any]:
        if name == "say":
            text = str((body or {}).get("text", "")).strip()[:500]
            send = getattr(self.brain, "send_text", None)
            if not text:
                return {"ok": False, "error": "empty message"}
            return send(text) if callable(send) else {"ok": False, "error": "no voice session"}
        if name == "stop":
            return self.brain.executor.stop("gui")
        if name == "ptt":
            toggle = getattr(self.brain, "ptt_toggle", None)
            if not callable(toggle):
                return {"ok": False}
            want = (body or {}).get("on")
            return toggle(want) if isinstance(want, bool) else toggle()
        return {"ok": False, "error": "unknown control"}

    def _handler(self) -> type[BaseHTTPRequestHandler]:
        dash = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args: Any) -> None:
                pass

            def _send(self, code: int, body: bytes, ctype: str) -> None:
                self.send_response(code)
                self.send_header("Content-Type", ctype)
                self.send_header("Content-Length", str(len(body)))
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                self.wfile.write(body)

            def do_GET(self) -> None:
                url = urlparse(self.path)
                try:
                    if url.path in ("/", "/index.html"):
                        self._send(200, PAGE.read_bytes(), "text/html; charset=utf-8")
                    elif url.path == "/status":
                        body = json.dumps(dash.brain.executor.status(), default=str).encode()
                        self._send(200, body, "application/json")
                    elif url.path.startswith("/static/"):
                        f = dash.resolve_static(url.path[len("/static/"):])
                        if f is None:
                            self._send(404, b"not found", "text/plain")
                        else:
                            self._send(200, f.read_bytes(), STATIC_TYPES[f.suffix.lower()])
                    elif url.path == "/health":
                        self._send(200, json.dumps(dash.health()).encode(), "application/json")
                    elif url.path == "/camera":
                        self._send(200, json.dumps(dash.camera_info()).encode(), "application/json")
                    elif url.path == "/stream":
                        self._mjpeg()
                    elif url.path == "/coverage":
                        skill = parse_qs(url.query).get("skill", [""])[0]
                        self._send(200, json.dumps(dash.coverage(skill), default=str).encode(), "application/json")
                    elif url.path == "/frame":
                        frame = dash.resolve_frame(parse_qs(url.query).get("path", [""])[0])
                        if frame is None:
                            self._send(404, b"not found", "text/plain")
                        else:
                            self._send(200, frame.read_bytes(), "image/jpeg")
                    elif url.path == "/events":
                        self._stream()
                    else:
                        self._send(404, b"not found", "text/plain")
                except (BrokenPipeError, ConnectionResetError):
                    pass

            def do_POST(self) -> None:
                url = urlparse(self.path)
                try:
                    if not is_local_request(self.client_address[0], self.headers.get("Origin")):
                        self._send(403, b"local only", "text/plain")
                    elif url.path.startswith("/control/"):
                        length = min(int(self.headers.get("Content-Length") or 0), 4096)
                        raw = self.rfile.read(length) if length else b""
                        try:
                            payload = json.loads(raw) if raw else {}
                        except json.JSONDecodeError:
                            payload = {}
                        result = dash.control(url.path[len("/control/"):], payload if isinstance(payload, dict) else {})
                        body = json.dumps(result, default=str).encode()
                        self._send(200, body, "application/json")
                    else:
                        self._send(404, b"not found", "text/plain")
                except (BrokenPipeError, ConnectionResetError):
                    pass

            def _mjpeg(self) -> None:
                hub = dash.camera_hub
                if hub is None:
                    self._send(404, b"no camera", "text/plain")
                    return
                self.send_response(200)
                self.send_header("Content-Type", f"multipart/x-mixed-replace; boundary={MJPEG_BOUNDARY}")
                self.send_header("Cache-Control", "no-store")
                self.send_header("Connection", "close")
                self.end_headers()
                last_ts: float | None = None
                last_sent = 0.0
                try:
                    while not dash._stopping.is_set():
                        try:
                            jpeg, ts, _source = hub.latest()
                        except Exception:
                            jpeg, ts = None, None
                        now = time.monotonic()
                        # Repeat an unchanged frame now and then so a closed client is noticed.
                        if jpeg and (ts != last_ts or now - last_sent > STREAM_REPEAT_S):
                            self.wfile.write(
                                f"--{MJPEG_BOUNDARY}\r\nContent-Type: image/jpeg\r\n"
                                f"Content-Length: {len(jpeg)}\r\n\r\n".encode() + jpeg + b"\r\n"
                            )
                            self.wfile.flush()
                            last_ts, last_sent = ts, now
                        time.sleep(1.0 / STREAM_FPS)
                except (BrokenPipeError, ConnectionResetError, OSError):
                    pass

            def _stream(self) -> None:
                q: queue.Queue[Event] = queue.Queue()
                # Register before snapshotting history so no event falls in the gap;
                # events seen in both are skipped by identity.
                with dash._clients_lock:
                    dash._clients.append(q)
                try:
                    with dash.brain.bus._lock:
                        replay = list(dash.brain.bus.history)
                    seen = {id(e) for e in replay}
                    self.send_response(200)
                    self.send_header("Content-Type", "text/event-stream")
                    self.send_header("Cache-Control", "no-store")
                    self.send_header("Connection", "close")
                    self.end_headers()
                    for e in replay:
                        self.wfile.write(f"data: {_event_json(e)}\n\n".encode())
                    # The page shows only the current session of a replay, so it must know where it ends.
                    self.wfile.write(b"event: replay_end\ndata: {}\n\n")
                    self.wfile.flush()
                    while not dash._stopping.is_set():
                        try:
                            e = q.get(timeout=KEEPALIVE_S)
                        except queue.Empty:
                            self.wfile.write(b": keepalive\n\n")
                            self.wfile.flush()
                            continue
                        if id(e) in seen:
                            continue
                        self.wfile.write(f"data: {_event_json(e)}\n\n".encode())
                        self.wfile.flush()
                except (BrokenPipeError, ConnectionResetError, OSError):
                    pass
                finally:
                    with dash._clients_lock:
                        dash._clients.remove(q)

        return Handler


class DemoCameraHub:
    """Fake camera hub: replays dataset frames (or a synthetic scene) and reports "rollout" while a skill runs."""

    def __init__(self, brain: Brain, dataset: str | None = None, fps: float = 8.0, stale_s: float = 0.0) -> None:
        self.brain = brain
        self.fps = fps
        self.stale_s = stale_s
        self._frames: list[bytes] = [self._synthetic(0)]
        self._n = 0
        self._lock = threading.Lock()
        threading.Thread(target=self._load, args=(dataset,), name="demo-frames", daemon=True).start()
        threading.Thread(target=self._tick, name="demo-camera", daemon=True).start()

    @staticmethod
    def _synthetic(n: int) -> bytes:
        import cv2
        import numpy as np

        img = np.full((480, 640, 3), (74, 66, 58), np.uint8)
        cv2.rectangle(img, (430, 300), (610, 450), (230, 230, 230), 3)
        cv2.circle(img, (160 + (n * 6) % 200, 200), 34, (60, 70, 200), -1)
        ok, buf = cv2.imencode(".jpg", img)
        return buf.tobytes()

    def _load(self, dataset: str | None) -> None:
        from brain.frames import DatasetFrameSource

        root = dataset or os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data/claudeo_bisio_pick_reindeer")
        frames: list[bytes] = []
        try:
            with tempfile.TemporaryDirectory() as tmp:
                for idx in range(0, 460, 23):
                    frames.append(DatasetFrameSource(root, which=idx, frames_dir=Path(tmp)).grab())
        except Exception as exc:
            photo = Path(__file__).resolve().parent.parent / "tests/fixtures/new_table_all_three.jpg"
            if photo.is_file():
                print(f"demo camera: dataset frames unavailable ({exc!r}); using {photo.name}")
                frames = [photo.read_bytes()]
            else:
                print(f"demo camera: dataset frames unavailable ({exc!r}); using a synthetic scene")
                frames = [self._synthetic(n) for n in range(40)]
        with self._lock:
            self._frames = frames

    def _tick(self) -> None:
        while True:
            self._n += 1
            time.sleep(1.0 / self.fps)

    def latest(self) -> tuple[bytes | None, float, str]:
        with self._lock:
            frame = self._frames[self._n % len(self._frames)]
        return frame, time.time() - self.stale_s, "rollout" if self.brain.executor.busy else "camera"


class _DemoFeasibility:
    """Fake coverage map: demo start positions as a loose cluster."""

    def coverage(self, skill: Any) -> dict[str, Any]:
        skill = skill.id
        rng = random.Random(skill)
        pts = [
            {"x": round(rng.gauss(0.38, 0.07), 3), "y": round(rng.gauss(0.7, 0.06), 3), "sequence": f"claudeo_bisio_demo_episode_{i:06d}"}
            for i in range(10)
        ]
        return {"ok": True, "skill": skill, "target": skill.rsplit("_", 1)[-1], "demo_positions": pts}


class _DemoPerception:
    """MockPerception plus the current demo camera frame saved on every call."""

    def __init__(self, inner: Any, hub: DemoCameraHub, skills: dict[str, Any], long_text: bool = False) -> None:
        self.inner = inner
        self.hub = hub
        self.skills = skills
        self.long_text = long_text
        self.checks = 0

    def _frame(self) -> str | None:
        from brain.frames import save_jpeg

        jpeg, _, _ = self.hub.latest()
        return str(save_jpeg(jpeg)) if jpeg else None

    def look(self, question: str) -> dict[str, Any]:
        return {
            **self.inner.look(question),
            "answer": "The reindeer, the snowman and Santa are on the table; the box is at the top.",
            "reasoning": LONG_REASON if self.long_text else "Three figurines on the white table, the red box at the top edge, the arm on the right.",
            "latency_s": 0.8,
            "model": "demo",
            "frame_path": self._frame(),
        }

    def check(self, question: str) -> dict[str, Any]:
        self.checks += 1
        target = next((s.target for s in self.skills.values() if s.check == question), "figure")
        name = "Santa" if target == "santa" else f"The {target}"
        if self.checks % 3 == 0:
            out = {"success": False, "reason": LONG_REASON if self.long_text else f"{name} is still on the table."}
        else:
            out = {"success": True, "reason": f"{name} is in the box."}
        return {**out, "frame_path": self._frame()}


class _DemoMosaico:
    def __init__(self, long_numbers: bool = False) -> None:
        self.long_numbers = long_numbers

    def run(self, query: str, skill: Any) -> dict[str, Any]:
        sid = skill.id if skill else None
        base = {"query": query, "skill": sid, "source": "mosaico", "ok": True}
        big = self.long_numbers
        demos, runs, passed, typical = (128, 23, 17, 123.4) if big else (10, 3, 2, 16.7)
        durations = [16.2, 17.1, 15.4, 18.9, 16.7, 14.3, 19.8, 16.0, 17.5, 15.9]
        if big:
            durations = [d * 7 for d in durations]
        if query == "demo_count":
            return {**base, "demo_count": demos, "summary": f"{demos} demos"}
        if query == "typical_duration":
            return {**base, "demo_count": demos, "median_s": typical, "min_s": min(durations), "max_s": max(durations), "durations_s": durations}
        if query == "success_rate":
            return {**base, "eval_runs": runs, "successes": passed, "success_rate": round(passed / runs, 3)}
        if query == "difficulty":
            return {
                **base,
                "label": "medium",
                "score": 1.0,
                "evidence": {"demo_count": demos, "eval_runs": runs, "success_rate": round(passed / runs, 3), "duration_cv": 0.09, "mean_attempts": 1.33},
            }
        if big:
            return {**base, "ok": False, "error": "mosaico unreachable"}
        return {**base, "datasets": [], "total_demos": demos, "eval_runs": runs}


LONG_REASON = (
    "A small brown figure with a red scarf sits left of centre on the grey mat, a white box is cut off by the "
    "right edge of the picture, and the arm's orange wrist partly hides the lower part of the table."
)
LONG_SUMMARY = (
    "Further right than any demo it was trained on, and close to the edge of the camera view, so it may "
    "reach short of the box or knock the figure over before it gets a grip."
)
LONG_USER = (
    "Could you put the reindeer in the box first, then the gingerbread snowman, and after that tidy "
    "up whatever is left on the table so it looks nice for the judges."
)
LONG_AGENT = (
    "The reindeer is further right than any of my demos, so I may struggle with the grip, but I will try it "
    "first, then the snowman, and I will check each one with the camera before I carry on to the next."
)

DEMO_AGENT = {
    "familiar": "[happy] The reindeer is where I practised it. Reindeer first, then the snowman, then Santa.",
    "edge": "[thoughtful] The reindeer is near the edge of my demos, so I may struggle. I will try anyway.",
    "unfamiliar": "[thoughtful] The reindeer is further right than my demos, so I may struggle. I will try anyway.",
}


def _demo_feasibility(cycle: int, skill: str, long_text: bool = False) -> dict[str, Any]:
    verdicts = [
        ("familiar", 0.35, 0.78, 0.03, True, "Familiar spot: close to several demos."),
        ("edge", 0.62, 0.62, 0.12, True, "Near the edge of the demo area; it may struggle."),
        ("unfamiliar", 0.86, 0.3, 0.38, False, "Further right than any demo; it may not manage."),
    ]
    verdict, x, y, dist, inside, summary = verdicts[cycle % 3]
    if long_text:
        # The long summary describes an unfamiliar spot; keep the verdict consistent with it.
        verdict, x, y, dist, inside, summary = (*verdicts[2][:5], LONG_SUMMARY)
    return {
        "ok": True, "skill": skill, "target": skill.rsplit("_", 1)[-1], "verdict": verdict,
        "position": {"x": x, "y": y}, "nearest_demo_distance": dist, "inside_demo_area": inside,
        "direction": "right" if x > 0.5 else None, "demo_count": 10, "summary": summary, "frame_path": None,
    }


def _demo_loop(brain: Brain, hub: DemoCameraHub, long_text: bool = False) -> None:
    ids = list(brain.skills)[:3]
    bus = brain.bus
    brain.perception = brain.executor.perception = _DemoPerception(brain.perception, hub, brain.skills, long_text)
    brain.mosaico = _DemoMosaico(long_text)
    mic = {"on": False}

    def pill(state: str, **extra: Any) -> None:
        bus.publish("voice_state", state=state, **extra)

    def ptt(on: bool | None = None) -> dict[str, Any]:
        mic["on"] = (not mic["on"]) if on is None else on
        bus.publish("mic_state", on=mic["on"])
        pill("listening" if mic["on"] else "idle")
        return {"ok": True, "on": mic["on"]}

    def say(text: str, seconds: float, latency_ms: int | None = None) -> None:
        extra = {"latency_ms": latency_ms} if latency_ms is not None else {}
        pill("speaking", **extra)
        bus.publish("agent_said", text=text)
        time.sleep(seconds)
        pill("idle")

    def type_text(text: str) -> dict[str, Any]:
        bus.publish("user_said", text=text, typed=True)
        pill("thinking")
        return {"ok": True}

    brain.ptt_toggle = ptt
    brain.send_text = type_text
    brain.voice_connected = not long_text
    bus.publish("voice_session", on=True)
    bus.publish("mic_state", on=False)
    say("[happy] Hello. Tell me what to move.", 2.0)
    cycle = 0
    while True:
        ptt(True)
        for i in range(25):
            bus.publish("mic_level", transient=True, rms=round(0.04 + 0.12 * abs(math.sin(i / 2.3)), 3))
            time.sleep(0.1)
        ptt(False)
        bus.publish("user_said", text=LONG_USER if long_text else "Put the reindeer, the snowman and Santa in the box.")
        pill("thinking")
        time.sleep(1.2)
        brain.call("look", {"question": "What is on the table?"})
        bus.publish("tool_call", tool="query_mosaico", params={"query": "feasibility", "skill": ids[0]})
        feas = _demo_feasibility(cycle, ids[0], long_text)
        bus.publish("tool_result", tool="query_mosaico", result=feas)
        for q in ("demo_count", "typical_duration", "success_rate", "difficulty", "overview"):
            brain.call("query_mosaico", {"query": q, "skill": ids[0]})
        say(LONG_AGENT if long_text else DEMO_AGENT[feas["verdict"]], 3.0, latency_ms=1180)
        brain.call("run_plan", {"steps": ids})
        while brain.executor.busy:
            time.sleep(0.5)
        say("All done. Anything else?", 2.0)
        if cycle % 2 == 1:
            type_text("How many demos do you have for the snowman?")
            time.sleep(1.0)
            say("Ten demos, all recorded on the same table.", 2.5, latency_ms=900)
        time.sleep(3)
        cycle += 1


def _use_long_skills(brain: Brain) -> None:
    """Put three skills with long names first in the registry (in place, the executor shares the dict)."""
    from dataclasses import replace

    base = list(brain.skills.values())[0]
    names = ["pick_place_gingerbreadsnowmanfigurine", "carefully_rearrange_the_whole_holiday_table_setting", "pick_place_extralargereindeerwithantlers"]
    longs = {n: replace(base, id=n, target=n.rsplit("_", 1)[-1]) for n in names}
    rest = list(brain.skills.items())
    brain.skills.clear()
    brain.skills.update(longs)
    brain.skills.update(rest)


def main() -> None:
    from brain.app import add_backend_args, build_brain

    ap = argparse.ArgumentParser()
    add_backend_args(ap)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--demo", action="store_true", help="fake camera, coverage and a looping mock plan, so the page can be checked alone")
    ap.add_argument("--demo-long", action="store_true", help="--demo with long names, sentences and numbers and unhealthy readiness, to check text fit")
    args = ap.parse_args()
    args.demo = args.demo or args.demo_long
    if args.demo:
        args.mock_speed = min(args.mock_speed, 8.0)
    args.dashboard_port = 0  # this entry point builds its own Dashboard, with the camera hub
    brain = build_brain(args)
    hub = DemoCameraHub(brain, args.frames_dataset, stale_s=30.0 if args.demo_long else 0.0) if args.demo else None
    if args.demo:
        brain.feasibility = _DemoFeasibility()
    if args.demo_long:
        _use_long_skills(brain)
    dash = Dashboard(brain, hub, args.host, args.port).start()
    print(f"dashboard: http://{args.host}:{dash.port}/")
    try:
        if args.demo:
            _demo_loop(brain, hub, args.demo_long)
        else:
            threading.Event().wait()
    except KeyboardInterrupt:
        brain.executor.stop("dashboard exit")


if __name__ == "__main__":
    main()
