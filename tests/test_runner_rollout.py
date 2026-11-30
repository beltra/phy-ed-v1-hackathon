import stat
import sys
import threading
import time
from pathlib import Path

from brain.registry import Skill
from brain.runner_rollout import RolloutRunner

FAKE = f'''#!{sys.executable}
import signal, sys, time, os, json
args = dict(a[2:].split("=", 1) for a in sys.argv[1:] if a.startswith("--") and "=" in a)
duration = float(args["duration"])
root = args["dataset.root"]
ignore = os.environ.get("FAKE_IGNORE_SIGINT") == "1"
stop = []
def on_int(sig, frm):
    print("Shutdown signal 2 received. Cleaning up", flush=True)
    stop.append(1)
signal.signal(signal.SIGINT, signal.SIG_IGN if ignore else on_int)
def say(m): print(m, flush=True)
say("Connecting robot (so101_follower)...")
say("Robot connected: so101")
say("Policy loaded: type=act, device=cpu")
say("Rollout setup complete, starting rollout...")
t0 = time.time()
while time.time() - t0 < duration and not stop:
    time.sleep(0.02)
say("Episodic control loop ended")
say("Returning robot to initial position before shutdown...")
time.sleep(0.1)
os.makedirs(root + "/meta", exist_ok=True)
open(root + "/meta/info.json", "w").write("{{}}")
say("Rollout finished")
'''


def make_skill(tmp_path, *, duration=0.5, checkpoint=True):
    ckpt = tmp_path / "ckpt"
    ckpt.mkdir(exist_ok=True)
    return Skill(
        id="pick_place_reindeer", skill="pick_place", target="reindeer",
        task="Pick up the reindeer and put it in the box",
        checkpoint=ckpt if checkpoint else None,
        dataset="claudeo_bisio_pick_reindeer", duration_s=duration, check="?", retries=1,
    )


def make_runner(tmp_path, events=None, **kw):
    exe = tmp_path / "fake-rollout"
    exe.write_text(FAKE)
    exe.chmod(exe.stat().st_mode | stat.S_IXUSR)
    return RolloutRunner(
        executable=[str(exe)],
        env={"FOLLOWER_PORT": "/dev/ttyFAKE"},
        data_dir=tmp_path / "data",
        log_dir=tmp_path / "logs",
        callback=(lambda k, d: events.append(k)) if events is not None else None,
        **kw,
    )


def test_normal_end(tmp_path):
    events = []
    runner = make_runner(tmp_path, events)
    res = runner.run(make_skill(tmp_path), threading.Event())
    assert res.ok, res.error
    assert res.dataset_root and Path(res.dataset_root).exists()
    assert events[0] == "spawned"
    for kind in ("policy_loaded", "control_running", "loop_ended", "finished", "exited"):
        assert kind in events
    assert runner.last_timing["control_s"] >= 0.45
    assert runner.last_timing["startup_s"] < runner.last_timing["wall_s"]
    logs = list((tmp_path / "logs").glob("rollout_*.log"))
    assert len(logs) == 1 and "Rollout finished" in logs[0].read_text()


def test_cancel_sigint_handled(tmp_path):
    runner = make_runner(tmp_path, sigint_grace_s=5)
    cancel = threading.Event()
    threading.Timer(0.5, cancel.set).start()
    t0 = time.monotonic()
    res = runner.run(make_skill(tmp_path, duration=30), cancel)
    assert res.cancelled and not res.ok
    assert time.monotonic() - t0 < 5
    assert res.dataset_root is not None  # the fake saves on SIGINT, like the real teardown


def test_sigint_ignored_escalates(tmp_path, monkeypatch):
    monkeypatch.setenv("FAKE_IGNORE_SIGINT", "1")
    events = []
    runner = make_runner(tmp_path, events, sigint_grace_s=0.5, sigterm_grace_s=5)
    cancel = threading.Event()
    threading.Timer(0.5, cancel.set).start()
    res = runner.run(make_skill(tmp_path, duration=30), cancel)
    assert res.cancelled
    sent = [k for k in events if k == "stop_signal"]
    assert len(sent) >= 2  # SIGINT then SIGTERM (the fake dies on SIGTERM)


def test_missing_checkpoint_refused(tmp_path):
    runner = make_runner(tmp_path)
    res = runner.run(make_skill(tmp_path, checkpoint=False), threading.Event())
    assert not res.ok and "checkpoint" in res.error
    assert not (tmp_path / "logs").exists()


def test_dry_run_prints_command(tmp_path, capsys):
    runner = make_runner(tmp_path, dry_run=True)
    res = runner.run(make_skill(tmp_path), threading.Event())
    out = capsys.readouterr().out
    assert res.ok
    assert "--strategy.type=episodic" in out and "--dataset.video=false" in out
    assert "--teleop" not in out


class RecordingHub:
    foxglove_host = "127.0.0.1"
    foxglove_port = 8766

    def __init__(self, calls):
        self.calls = calls

    def release_for_rollout(self):
        self.calls.append("release")

    def resume_after_rollout(self):
        self.calls.append("resume")


def test_camera_hub_released_and_resumed_around_rollout(tmp_path):
    calls = []
    runner = make_runner(tmp_path, calls, camera_hub=RecordingHub(calls))
    res = runner.run(make_skill(tmp_path), threading.Event())
    assert res.ok, res.error
    assert calls.index("release") < calls.index("spawned") < calls.index("exited") < calls.index("resume")
    assert calls[-1] == "camera_resumed"


def test_camera_hub_resumed_when_spawn_fails(tmp_path):
    calls = []
    runner = make_runner(tmp_path, calls, camera_hub=RecordingHub(calls))
    runner.executable = [str(tmp_path / "does-not-exist")]
    res = runner.run(make_skill(tmp_path), threading.Event())
    assert not res.ok
    assert calls[0] == "release" and "resume" in calls


def test_display_flags(tmp_path):
    skill = make_skill(tmp_path)
    plain, _ = make_runner(tmp_path).build_command(skill, "s")
    assert "--display_data=false" in plain
    assert not any(a.startswith("--display_mode") for a in plain)
    argv, _ = make_runner(tmp_path, camera_hub=RecordingHub([])).build_command(skill, "s")
    for flag in (
        "--display_data=true",
        "--display_mode=foxglove",
        "--display_ip=127.0.0.1",
        "--display_port=8766",
        "--display_compressed_images=true",
    ):
        assert flag in argv
    assert "--display_data=false" not in argv


class StateHub(RecordingHub):
    """Joint positions over time: at rest, away doing the task, then back at rest."""

    def __init__(self, calls, away_s=0.3, back_s=0.6):
        super().__init__(calls)
        self.t0 = None
        self.seq = 0
        self.away_s, self.back_s = away_s, back_s

    def latest_state(self):
        now = time.monotonic()
        if self.t0 is None:
            self.t0 = now
        t = now - self.t0
        pose = [0.0] * 6 if t < self.away_s or t > self.back_s else [90.0, 60.0, 0.0, 0.0, 0.0, 30.0]
        self.seq += 1
        return pose, now, self.seq


def test_stops_early_when_back_home(tmp_path, monkeypatch):
    import brain.runner_rollout as rr
    from brain.home_watch import HomeWatch

    monkeypatch.setattr(rr, "HomeWatch", lambda: HomeWatch(hold_s=0.2, min_elapsed_s=0.3))
    calls = []
    runner = make_runner(tmp_path, calls, camera_hub=StateHub(calls))
    t0 = time.monotonic()
    res = runner.run(make_skill(tmp_path, duration=10.0), threading.Event())
    assert res.ok, res.error
    assert "home_reached" in calls and time.monotonic() - t0 < 5.0
    assert res.dataset_root is not None


def test_no_early_stop_when_disabled(tmp_path, monkeypatch):
    import brain.runner_rollout as rr
    from brain.home_watch import HomeWatch

    monkeypatch.setattr(rr, "HomeWatch", lambda: HomeWatch(hold_s=0.2, min_elapsed_s=0.3))
    calls = []
    runner = make_runner(tmp_path, calls, camera_hub=StateHub(calls), stop_at_home=False)
    res = runner.run(make_skill(tmp_path, duration=1.5), threading.Event())
    assert res.ok, res.error
    assert "home_reached" not in calls


def test_skill_rollout_args_are_appended(tmp_path):
    from dataclasses import replace

    rename = '--rename_map={"observation.images.top": "observation.images.camera1"}'
    skill = replace(make_skill(tmp_path), rollout_args=(rename,))
    argv, _ = make_runner(tmp_path).build_command(skill, "stamp")
    assert argv[-1] == rename


def test_warm_start_reuses_a_preimported_process(tmp_path):
    fake = tmp_path / "fake-rollout"
    fake.write_text(FAKE)
    entry = tmp_path / "fake_entry.py"
    entry.write_text(f"import runpy\ndef main():\n    runpy.run_path({str(fake)!r}, run_name='__main__')\n")
    calls = []
    runner = make_runner(tmp_path, calls, prewarm=True, zygote_target=f"{entry}:main",
                         zygote_python=sys.executable)
    try:
        assert runner._zygote_ready.wait(10)
        first = runner._zygote.pid
        res = runner.run(make_skill(tmp_path), threading.Event())
        assert res.ok, res.error
        assert res.dataset_root is not None
        log = sorted((tmp_path / "logs").glob("rollout_*.log"))[-1].read_text()
        assert "Rollout finished" in log
        # A fresh warm process is waiting for the next skill.
        assert runner._zygote is not None and runner._zygote.pid != first
        assert runner._zygote_ready.wait(10)
        res = runner.run(make_skill(tmp_path), threading.Event())
        assert res.ok, res.error
    finally:
        runner.close()


def test_warm_process_is_stopped_like_a_normal_one(tmp_path):
    fake = tmp_path / "fake-rollout"
    fake.write_text(FAKE)
    entry = tmp_path / "fake_entry.py"
    entry.write_text(f"import runpy\ndef main():\n    runpy.run_path({str(fake)!r}, run_name='__main__')\n")
    runner = make_runner(tmp_path, [], prewarm=True, zygote_target=f"{entry}:main", zygote_python=sys.executable)
    try:
        assert runner._zygote_ready.wait(10)
        cancel = threading.Event()
        threading.Timer(0.5, cancel.set).start()
        res = runner.run(make_skill(tmp_path, duration=10.0), cancel)
        assert res.cancelled and res.dataset_root is not None  # SIGINT reached lerobot's handler
    finally:
        runner.close()


def test_old_recordings_are_pruned(tmp_path):
    import os

    data = tmp_path / "data"
    for i in range(5):
        d = data / f"pick_place_reindeer_2026112{i}_100000"
        (d / "meta").mkdir(parents=True)
        os.utime(d, (1000 + i, 1000 + i))
    (data / "notes").mkdir()  # not a rollout recording: left alone
    runner = make_runner(tmp_path, keep_rollouts=3)
    res = runner.run(make_skill(tmp_path), threading.Event())
    assert res.ok, res.error
    left = sorted(p.name for p in data.iterdir())
    assert "notes" in left and len(left) == 4
    assert Path(res.dataset_root).name in left
