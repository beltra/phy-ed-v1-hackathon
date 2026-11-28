import threading
import time

from brain.events import EventBus
from brain.executor import PlanExecutor
from brain.perception import MockPerception
from brain.registry import load_registry
from brain.runner import MockRunner


def make(tmp_path, *, fail=(), checks=(), speed=100.0):
    skills = load_registry()
    bus = EventBus(tmp_path / "events.jsonl")
    ex = PlanExecutor(skills, MockRunner(speed=speed, fail_skills=set(fail)), MockPerception(check_results=list(checks)), bus)
    return ex, bus


def kinds(bus):
    return [e.kind for e in bus.history if e.kind != "step_starting"]


def wait_idle(ex, timeout=10):
    t0 = time.time()
    while ex.busy and time.time() - t0 < timeout:
        time.sleep(0.01)
    assert not ex.busy


def test_plan_runs_all_steps(tmp_path):
    ex, bus = make(tmp_path)
    assert ex.run_plan(["pick_place_reindeer", "pick_place_snowman"])["ok"]
    wait_idle(ex)
    assert kinds(bus) == ["plan_started", "step_started", "check_passed", "step_started", "check_passed", "plan_done"]
    assert ex.status()["done"] == ["pick_place_reindeer", "pick_place_snowman"]


def test_failed_check_retries_once_then_moves_on(tmp_path):
    ex, bus = make(tmp_path, checks=[False, False, True])
    ex.run_plan(["pick_place_reindeer", "pick_place_snowman"])
    wait_idle(ex)
    assert kinds(bus) == [
        "plan_started", "step_started", "check_failed", "retrying", "step_started", "check_failed",
        "step_failed", "step_started", "check_passed", "plan_done",
    ]
    st = ex.status()
    assert st["failed"] == ["pick_place_reindeer"] and st["done"] == ["pick_place_snowman"]


def test_retry_succeeds(tmp_path):
    ex, bus = make(tmp_path, checks=[False, True])
    ex.run_plan(["pick_place_reindeer"])
    wait_idle(ex)
    assert ex.status()["done"] == ["pick_place_reindeer"]
    assert "step_failed" not in kinds(bus)


def test_runner_error_counts_as_failed_attempt(tmp_path):
    ex, bus = make(tmp_path, fail={"pick_place_reindeer"})
    ex.run_plan(["pick_place_reindeer"])
    wait_idle(ex)
    assert ex.status()["failed"] == ["pick_place_reindeer"]


def test_unknown_skill_rejected(tmp_path):
    ex, _ = make(tmp_path)
    r = ex.run_plan(["fly"])
    assert not r["ok"] and "fly" in r["error"]


def test_second_plan_rejected_while_running(tmp_path):
    ex, _ = make(tmp_path, speed=5.0)
    ex.run_plan(["pick_place_reindeer"])
    assert not ex.run_plan(["pick_place_snowman"])["ok"]
    ex.stop()


def test_stop_mid_skill(tmp_path):
    ex, bus = make(tmp_path, speed=1.0)
    ex.run_plan(["pick_place_reindeer", "pick_place_snowman"])
    time.sleep(0.2)
    t0 = time.time()
    ex.stop()
    assert time.time() - t0 < 2
    assert not ex.busy
    assert kinds(bus)[-1] == "plan_stopped"
    assert "check_passed" not in kinds(bus)


def test_pause_holds_at_boundary_and_replace_next(tmp_path):
    ex, bus = make(tmp_path, speed=50.0)  # 25 s skill -> 0.5 s
    ex.run_plan(["pick_place_reindeer", "pick_place_snowman"])
    time.sleep(0.1)
    ex.pause()
    t0 = time.time()
    while "paused" not in kinds(bus) and time.time() - t0 < 5:
        time.sleep(0.01)
    assert "paused" in kinds(bus)
    assert ex.status()["state"] == "paused"
    assert ex.replace_next("pick_place_santa")["replaced"] == "pick_place_snowman"
    ex.resume()
    wait_idle(ex)
    assert ex.status()["done"] == ["pick_place_reindeer", "pick_place_santa"]


def test_status_progress(tmp_path):
    ex, _ = make(tmp_path, speed=1.0)
    ex.run_plan(["pick_place_reindeer"])
    time.sleep(0.3)
    cur = ex.status()["current"]
    assert cur["skill"] == "pick_place_reindeer" and 0 < cur["progress"] < 0.2
    ex.stop()
