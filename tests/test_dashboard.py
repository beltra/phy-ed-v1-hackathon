import json
import time
import urllib.error
import urllib.request

import pytest

from brain.app import add_backend_args, build_brain
from brain.dashboard import Dashboard, is_local_request
from brain.events import EventBus
from brain.executor import PlanExecutor
from brain.perception import MockPerception
from brain.registry import load_registry
from brain.runner import MockRunner
from brain.tools import Brain, NoMosaico


@pytest.fixture
def dash(tmp_path):
    skills = load_registry()
    bus = EventBus(tmp_path / "events.jsonl")
    perception = MockPerception()
    executor = PlanExecutor(skills, MockRunner(speed=200.0), perception, bus)
    brain = Brain(skills, executor, perception, bus, NoMosaico())
    frames = tmp_path / "logs" / "frames"
    frames.mkdir(parents=True)
    d = Dashboard(brain, port=0, frames_dir=frames).start()
    yield d, frames
    d.stop()


def get(d, path):
    return urllib.request.urlopen(f"http://127.0.0.1:{d.port}{path}", timeout=5)


def wait_idle(brain, timeout=10):
    t0 = time.time()
    while brain.executor.busy and time.time() - t0 < timeout:
        time.sleep(0.01)
    assert not brain.executor.busy


def test_page_and_status(dash):
    d, _ = dash
    assert b"<title>SO-101 claudeo_bisio</title>" in get(d, "/").read()
    assert json.load(get(d, "/status"))["state"] == "idle"
    first = d.brain.skills and next(iter(d.brain.skills))
    d.brain.call("run_plan", {"steps": [first]})
    wait_idle(d.brain)
    st = json.load(get(d, "/status"))
    assert st["done"] == [first] and st["state"] == "idle"


def test_events_stream_replays_and_follows(dash):
    d, _ = dash
    d.brain.bus.publish("user_said", text="hello")
    resp = get(d, "/events")
    lines = []
    d.brain.bus.publish("agent_said", text="hi")
    while len(lines) < 2:
        line = resp.readline().decode()
        if line.startswith("data: ") and line != "data: {}\n":
            lines.append(json.loads(line[6:]))
    resp.close()
    assert [e["kind"] for e in lines] == ["user_said", "agent_said"]
    assert lines[0]["data"] == {"text": "hello"}


def test_frame_serves_only_logs_frames(dash, tmp_path):
    d, frames = dash
    (frames / "a.jpg").write_bytes(b"\xff\xd8jpeg")
    outside = tmp_path / "secret.jpg"
    outside.write_bytes(b"\xff\xd8secret")
    (frames / "notes.txt").write_text("x")
    assert get(d, f"/frame?path={frames / 'a.jpg'}").read() == b"\xff\xd8jpeg"
    for bad in [str(outside), str(frames / ".." / "secret.jpg"), "/etc/passwd", "../../etc/passwd", "", str(frames / "notes.txt"), str(frames)]:
        with pytest.raises(urllib.error.HTTPError) as exc:
            get(d, "/frame?path=" + urllib.request.quote(bad))
        assert exc.value.code == 404


def test_default_frames_dir_is_repo_logs_frames():
    import argparse

    ap = argparse.ArgumentParser()
    add_backend_args(ap)
    d = Dashboard(build_brain(ap.parse_args(["--dashboard-port", "0"])), port=0)
    try:
        assert d.frames_dir.parts[-2:] == ("logs", "frames")
        assert d.resolve_frame("/etc/passwd") is None
    finally:
        d._server.server_close()


class FakeHub:
    def __init__(self, jpeg=b"\xff\xd8fake\xff\xd9", source="camera"):
        self.jpeg, self.source = jpeg, source

    def latest(self):
        return self.jpeg, time.time(), self.source


class FakeFeasibility:
    def coverage(self, skill):
        return {"ok": True, "skill": skill, "target": "reindeer", "demo_positions": [{"x": 0.4, "y": 0.5, "sequence": "s"}]}


def post(d, path, headers=None, body=None):
    data = json.dumps(body).encode() if body is not None else None
    req = urllib.request.Request(f"http://127.0.0.1:{d.port}{path}", method="POST", headers=headers or {}, data=data)
    return urllib.request.urlopen(req, timeout=5)


def test_static_fonts_served_and_traversal_rejected(dash):
    d, _ = dash
    assert get(d, "/static/fonts/Manrope-Bold.ttf").headers["Content-Type"] == "font/ttf"
    assert b"@font-face" in get(d, "/static/dashboard.css").read()
    for bad in ["/static/../dashboard.py", "/static/%2e%2e/dashboard.py", "/static/fonts/", "/static/nope.css"]:
        with pytest.raises(urllib.error.HTTPError) as exc:
            get(d, bad)
        assert exc.value.code == 404


def test_stream_camera_and_coverage_without_hub_or_feasibility(dash):
    d, _ = dash
    assert json.load(get(d, "/camera")) == {"has_frame": False, "source": "none", "age_s": None}
    with pytest.raises(urllib.error.HTTPError) as exc:
        get(d, "/stream")
    assert exc.value.code == 404
    assert json.load(get(d, "/coverage?skill=pick_place_reindeer")) == {"ok": False}


def test_stream_serves_mjpeg_from_hub(dash):
    d, _ = dash
    d.camera_hub = FakeHub(source="rollout")
    resp = get(d, "/stream")
    assert resp.headers["Content-Type"].startswith("multipart/x-mixed-replace")
    head = resp.read(120)
    resp.close()
    assert b"--frame" in head and b"image/jpeg" in head
    info = json.load(get(d, "/camera"))
    assert info["has_frame"] and info["source"] == "rollout" and info["age_s"] < 2


def test_coverage_uses_brain_feasibility(dash):
    d, _ = dash
    d.brain.feasibility = FakeFeasibility()
    out = json.load(get(d, "/coverage?skill=pick_place_reindeer"))
    assert out["ok"] and out["demo_positions"][0]["x"] == 0.4


def test_control_stop_and_ptt(dash):
    d, _ = dash
    assert json.load(post(d, "/control/stop"))["reason"] == "gui"
    assert json.load(post(d, "/control/ptt")) == {"ok": False}
    d.brain.ptt_toggle = lambda: {"ok": True, "on": True}
    assert json.load(post(d, "/control/ptt")) == {"ok": True, "on": True}
    with pytest.raises(urllib.error.HTTPError) as exc:
        post(d, "/control/stop", {"Origin": "http://evil.example"})
    assert exc.value.code == 403


def test_post_is_local_only():
    assert is_local_request("127.0.0.1", None)
    assert is_local_request("::1", "http://localhost:8765")
    assert not is_local_request("192.168.1.20", None)
    assert not is_local_request("127.0.0.1", "http://evil.example")


def test_events_stream_marks_end_of_replay_and_skips_transient(dash):
    d, _ = dash
    d.brain.bus.publish("user_said", text="hello")
    d.brain.bus.publish("mic_level", transient=True, rms=0.2)
    resp = get(d, "/events")
    lines = []
    while "event: replay_end\n" not in lines:
        lines.append(resp.readline().decode())
    d.brain.bus.publish("mic_level", transient=True, rms=0.3)
    live = ""
    while not live.startswith("data: ") or live == "data: {}\n":
        live = resp.readline().decode()
    resp.close()
    assert [json.loads(x[6:])["kind"] for x in lines if x.startswith("data: ") and x != "data: {}\n"] == ["user_said"]
    assert json.loads(live[6:])["data"] == {"rms": 0.3}


def test_transient_events_reach_subscribers_but_not_log_or_history(tmp_path):
    bus = EventBus(tmp_path / "e.jsonl")
    seen = []
    bus.subscribe(seen.append)
    bus.publish("mic_level", transient=True, rms=0.1)
    bus.publish("voice_state", state="listening")
    assert [e.kind for e in seen] == ["mic_level", "voice_state"]
    assert [e.kind for e in bus.history] == ["voice_state"]
    logged = [json.loads(line)["kind"] for line in (tmp_path / "e.jsonl").read_text().splitlines()]
    assert logged == ["voice_state"]


def test_health_reports_camera_voice_and_mosaico(dash):
    d, _ = dash
    h = json.load(get(d, "/health"))
    assert h == {"camera": {"has_frame": False, "source": "none", "age_s": None}, "voice": {"connected": False}, "mosaico": {"ok": None}}
    d.camera_hub = FakeHub(source="camera")
    d.brain.voice_connected = True
    d.brain.call("query_mosaico", {"query": "overview"})
    h = json.load(get(d, "/health"))
    assert h["camera"]["has_frame"] and h["voice"] == {"connected": True}
    assert h["mosaico"]["ok"] is False  # NoMosaico answers ok: false


def test_health_ignores_feasibility_for_mosaico_flag(dash):
    d, _ = dash
    first = next(iter(d.brain.skills))
    d.brain.call("query_mosaico", {"query": "feasibility", "skill": first})
    assert json.load(get(d, "/health"))["mosaico"]["ok"] is None


def test_control_say(dash):
    d, _ = dash
    out = json.load(post(d, "/control/say", body={"text": "hello"}))
    assert out["ok"] is False
    sent = []
    d.brain.send_text = lambda t: sent.append(t) or {"ok": True}
    assert json.load(post(d, "/control/say", body={"text": "  move it  "})) == {"ok": True}
    assert sent == ["move it"]
    assert json.load(post(d, "/control/say", body={"text": " "}))["ok"] is False


def test_control_ptt_explicit_state(dash):
    d, _ = dash
    calls = []
    d.brain.ptt_toggle = lambda on=None: calls.append(on) or {"ok": True, "on": bool(on)}
    post(d, "/control/ptt", body={"on": True})
    post(d, "/control/ptt", body={})
    assert calls == [True, None]


def test_demo_feasibility_takes_a_skill_object(dash):
    from brain.dashboard import _DemoFeasibility

    d, _ = dash
    skill = next(iter(d.brain.skills.values()))
    out = _DemoFeasibility().coverage(skill)
    assert out["ok"] and out["skill"] == skill.id and len(out["demo_positions"]) == 10
