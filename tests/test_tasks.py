import sys
import time
from pathlib import Path

from brain.events import EventBus
from brain.executor import PlanExecutor
from brain.perception import MockPerception
from brain.registry import REPO_ROOT, load_registry, load_tasks
from brain.runner import MockRunner


def wait_idle(ex, timeout=10):
    t0 = time.time()
    while ex.busy and time.time() - t0 < timeout:
        time.sleep(0.01)
    assert not ex.busy


class RecordingPerception(MockPerception):
    """Records what each check received and returns a fixed start frame."""

    def __init__(self, checks=()):
        super().__init__(check_results=list(checks))
        self.calls: list[tuple[str, bytes | None]] = []
        self.snapshots = 0

    def snapshot(self) -> bytes:
        self.snapshots += 1
        return b"start-frame"

    def check(self, question, start_frame=None):
        self.calls.append((question, start_frame))
        return super().check(question, start_frame)


def make(tmp_path, checks=()):
    skills = load_registry()
    bus = EventBus(tmp_path / "events.jsonl")
    perception = RecordingPerception(checks)
    ex = PlanExecutor(skills, MockRunner(speed=1000.0), perception, bus)
    return ex, bus, perception


def test_cube_task_and_skills_load():
    skills = load_registry()
    tasks = load_tasks(skills=skills)
    assert tasks["cube_tower"].steps == ("stack_tower", "push_tower")
    assert skills["push_tower"].requires == ("stack_tower",)
    assert skills["push_tower"].check_with_start and not skills["stack_tower"].check_with_start


def test_episode_range_selects_push_demos():
    skills = load_registry()
    push = skills["push_tower"]
    assert [i for i in range(100) if push.uses_episode(i)] == list(range(9, 100, 2))
    assert skills["stack_tower"].uses_episode(3) and skills["pick_place_santa"].uses_episode(3)


def test_push_skipped_when_stacking_failed(tmp_path):
    ex, bus, _ = make(tmp_path, checks=[False, False])
    ex.run_plan(["stack_tower", "push_tower"])
    wait_idle(ex)
    kinds = [e.kind for e in bus.history]
    assert kinds.count("step_started") == 2  # stack + its retry, never the push
    skipped = [e for e in bus.history if e.kind == "step_skipped"]
    assert skipped and skipped[0].data["skill"] == "push_tower"
    done = [e for e in bus.history if e.kind == "plan_done"][0].data
    assert done["failed"] == ["stack_tower"] and done["skipped"] == ["push_tower"]


def test_push_alone_runs_when_tower_already_built(tmp_path):
    ex, bus, _ = make(tmp_path)
    ex.run_plan(["push_tower"])
    wait_idle(ex)
    assert ex.status()["done"] == ["push_tower"]


def test_push_check_gets_the_frame_from_before_the_skill(tmp_path):
    ex, _, perception = make(tmp_path)
    ex.run_plan(["stack_tower", "push_tower"])
    wait_idle(ex)
    assert perception.calls[0] == (ex.skills["stack_tower"].check, None)
    assert perception.calls[1] == (ex.skills["push_tower"].check, b"start-frame")
    assert perception.snapshots == 1


def test_agent_prompt_lists_tasks():
    sys.path.insert(0, str(Path(REPO_ROOT) / "scripts"))
    from create_agent import build_prompt

    prompt = build_prompt()
    assert "# Tasks" in prompt and "cube_tower" in prompt and "stack_tower, push_tower" in prompt
    assert "task_on_table" in prompt
