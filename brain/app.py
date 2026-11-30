"""Wire a Brain from command-line choices (mock or real backends)."""

from __future__ import annotations

import argparse
import os
import threading

from dotenv import load_dotenv

from brain.events import Event, EventBus
from brain.executor import PlanExecutor
from brain.perception import MockPerception
from brain.registry import REPO_ROOT, load_registry, load_tasks, with_demo_durations
from brain.runner import MockRunner
from brain.tools import Brain, NoMosaico

DEMO_DATASET = os.path.expanduser("~/mosaico/data/claudeo_bisio_pick_snowman_t3")
# The table the mock scene starts from: dataset and episode whose first frame is shown before a plan.
MOCK_TABLES = {
    "toys": (DEMO_DATASET, 10),  # all three figurines and the box visible
    "cubes": (os.path.expanduser("~/mosaico/data/claudeo_bisio_cube_push_v2"), 0),  # a built tower; the only cube data on the laptop
    "pegs": (os.path.expanduser("~/mosaico/data/claudeo_bisio_pegs_cube"), 13),  # board and a loose rectangle
}


def add_backend_args(ap: argparse.ArgumentParser) -> None:
    g = ap.add_argument_group("backends")
    g.add_argument("--runner", choices=["mock", "rollout"], default="mock")
    g.add_argument("--perception", choices=["mock", "claude-api", "claude-cli"], default="mock")
    g.add_argument("--frames", choices=["camera", "dataset", "scene"], default="camera",
                   help="camera: live top camera; dataset: one stored frame; scene: a demo episode "
                        "replayed around each mock skill (before / during / after)")
    g.add_argument("--table", choices=sorted(MOCK_TABLES), default=None,
                   help="mock scene start table; sets --frames-dataset and --frames-episode")
    g.add_argument("--frames-dataset", default=DEMO_DATASET)
    g.add_argument("--frames-episode", type=int, default=10,
                   help="episode the scene starts from (10 of snowman_t3 shows all three figurines) and replays "
                        "when a skill has no mock_episode")
    g.add_argument("--frames-which", default="last", help="first | last | frame index")
    g.add_argument("--vlm-model", default="claude-opus-5-5", help="model for the post-skill success check")
    g.add_argument("--look-model", default="claude-opus-5-5",
                   help="model for look(); haiku is about 1 s faster but missed 3 of 6 built cube towers")
    g.add_argument("--mosaico", choices=["none", "local"], default="none",
                   help="local = MOSAICO_HOST/MOSAICO_PORT from .env")
    g.add_argument("--durations-from-mosaico", action=argparse.BooleanOptionalAction, default=True,
                   help="set each skill's rollout length from its slowest demo in Mosaico (+10%%)")
    g.add_argument("--ingest-rollouts", action="store_true",
                   help="ingest each recorded rollout into Mosaico with its checked outcome; off for the event: eval runs must not go into the shared Mosaico")
    g.add_argument("--stop-at-home", action=argparse.BooleanOptionalAction, default=True,
                   help="end a real rollout once the arm is back at its start pose after the task")
    g.add_argument("--prewarm", action=argparse.BooleanOptionalAction, default=True,
                   help="keep the next lerobot-rollout process imported in advance (saves 5-8 s per skill)")
    g.add_argument("--feasibility", action=argparse.BooleanOptionalAction, default=None,
                   help="feasibility check from demo coverage (default: on unless perception is mock)")
    g.add_argument("--dashboard-port", type=int, default=8765, help="0 disables the dashboard")
    g.add_argument("--mock-speed", type=float, default=5.0, help="mock runner time compression")
    g.add_argument("--mock-fail", default="", help="comma-separated skill ids the mock runner fails")
    g.add_argument("--dry-run", action="store_true",
                   help="rollout runner prints commands instead of moving the arm")


def _camera_hub():
    """The hub owns the top camera between skills; perception, feasibility and the GUI share it."""
    from brain.camera_hub import CameraHub

    hub = CameraHub(
        index=int(os.environ.get("TOP_CAM", "0")),
        width=int(os.environ.get("CAM_W", "640")),
        height=int(os.environ.get("CAM_H", "480")),
        fourcc=os.environ.get("CAM_FOURCC", "MJPG"),
    )
    hub.start()
    return hub


def _dataset_frames(args: argparse.Namespace):
    from brain.frames import DatasetFrameSource

    which = int(args.frames_which) if args.frames_which.isdigit() else args.frames_which
    return DatasetFrameSource(args.frames_dataset, episode=args.frames_episode, which=which)


def _ingest_outcomes(bus: EventBus, mosaico) -> None:
    """Rollouts are ingested after the camera check: Mosaico metadata is immutable after ingest."""

    def on_event(e: Event) -> None:
        if e.kind not in ("check_passed", "check_failed") or not e.data.get("dataset_root"):
            return

        def work() -> None:
            r = mosaico.ingest_rollout(
                e.data["dataset_root"],
                skill=e.data["skill"],
                success=e.kind == "check_passed",
                checkpoint=e.data.get("checkpoint") or "",
                attempt=int(e.data.get("attempt", 1)),
            )
            bus.publish("rollout_ingested", skill=e.data["skill"], result=r)

        threading.Thread(target=work, name="ingest", daemon=True).start()

    bus.subscribe(on_event)


def build_brain(args: argparse.Namespace) -> Brain:
    load_dotenv(REPO_ROOT / ".env")
    if getattr(args, "table", None):
        args.frames_dataset, args.frames_episode = MOCK_TABLES[args.table]
    skills = load_registry()
    tasks = load_tasks(skills=skills)
    bus = EventBus()

    uses_camera = args.perception != "mock" or args.feasibility
    camera_hub = _camera_hub() if args.frames == "camera" and (uses_camera or args.runner == "rollout") else None
    if args.frames == "scene":
        from brain.mock_scene import MockSceneHub

        camera_hub = MockSceneHub(args.frames_dataset, bus, skills, args.mock_speed, episode=args.frames_episode)
    frames = camera_hub if camera_hub is not None else (_dataset_frames(args) if args.frames == "dataset" else None)

    if args.runner == "rollout":
        from brain.runner_rollout import RolloutRunner

        runner = RolloutRunner(
            dry_run=args.dry_run,
            camera_hub=camera_hub,
            stop_at_home=args.stop_at_home,
            prewarm=args.prewarm,
            callback=lambda kind, data: bus.publish(f"runner_{kind}", **data),
        )
    else:
        runner = MockRunner(speed=args.mock_speed, fail_skills=set(filter(None, args.mock_fail.split(","))))

    if args.perception == "mock":
        perception = look_perception = MockPerception()
    else:
        from brain.perception_claude import ClaudePerception

        backend = "api" if args.perception == "claude-api" else "cli"
        task_text = {t.id: t.description for t in tasks.values()}
        perception = ClaudePerception(frames, model=args.vlm_model, backend=backend, tasks=task_text)
        look_perception = ClaudePerception(frames, model=args.look_model, backend=backend, tasks=task_text)

    if args.mosaico == "local":
        from brain.mosaico_q import MosaicoQueries

        mosaico = MosaicoQueries()
        # Counts and the overview need only the name listing (one call); fetch it now.
        def _warm() -> None:
            mosaico.run("overview", None)
            mosaico.warm_records(list(skills.values()))  # demo lengths, for duration and difficulty

        threading.Thread(target=_warm, name="mosaico-warm", daemon=True).start()
        if args.durations_from_mosaico:
            # skills is shared by the runner, executor, mock scene and Brain, so update it in place.
            report = with_demo_durations(skills, mosaico)
            bus.publish("skill_durations", skills=report)
            for skill_id, r in report.items():
                print(f"duration {skill_id}: {r['duration_s']:g} s from {r['source']}")
    else:
        mosaico = NoMosaico()

    feasibility = None
    if (args.feasibility if args.feasibility is not None else args.perception != "mock") and frames is not None:
        from brain.cube_detector import CubeDetector
        from brain.detector import DefaultDetector
        from brain.feasibility import FeasibilityChecker

        feasibility = FeasibilityChecker(frames, DefaultDetector(), cube_detector=CubeDetector())

    executor = PlanExecutor(skills, runner, perception, bus)
    # Brain.look uses look_perception; the executor's success checks keep the more accurate model.
    brain = Brain(skills, executor, look_perception, bus, mosaico, feasibility=feasibility)
    brain.camera_hub = camera_hub

    if args.ingest_rollouts and args.mosaico != "none":
        _ingest_outcomes(bus, mosaico)
    if args.dashboard_port:
        from brain.dashboard import Dashboard

        dash = Dashboard(brain, camera_hub=camera_hub, port=args.dashboard_port)
        dash.start()
        print(f"dashboard: http://127.0.0.1:{dash.port}/")
    return brain
