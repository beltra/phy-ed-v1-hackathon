"""Real skill runner: one `lerobot-rollout` process per skill.

The rollout is recorded as a one-episode LeRobot dataset (episodic strategy, no leader arm)
so the brain can ingest it to Mosaico together with the outcome afterwards.
"""

from __future__ import annotations

import atexit
import json
import os
import re
import shlex
import shutil
import signal
import subprocess
import sys
import threading
import time
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import TYPE_CHECKING

from brain.home_watch import HomeWatch
from brain.registry import REPO_ROOT, Skill
from brain.runner import RunResult

if TYPE_CHECKING:
    from brain.camera_hub import CameraHub

ProgressCallback = Callable[[str, dict], None]

# Log lines of lerobot 0.7.0 (rollout/context.py, scripts/lerobot_rollout.py,
# rollout/strategies/*.py) mapped to progress events. First match per event wins.
_MARKERS: tuple[tuple[str, str], ...] = (
    ("robot_connected", "Robot connected:"),
    ("policy_loaded", "Policy loaded:"),
    # Last line logged before strategy.run() starts the control loop.
    ("control_running", "Rollout setup complete, starting rollout"),
    ("loop_ended", "Episodic control loop ended"),
    ("returning_home", "Returning robot to initial position"),
    ("finished", "Rollout finished"),
)

# Rollout recordings are about 120 MB each (two cameras, every frame) and are not uploaded
# anywhere, so only the newest few are kept for debugging.
KEEP_ROLLOUTS = 3
_ROLLOUT_DIR_RE = re.compile(r"^[a-z0-9_]+_\d{8}_\d{6}$")

# Fraction of skill.duration_s the control loop must have run for a clean exit to count as ok.
_MIN_DURATION_FRACTION = 0.9


def _read_dotenv(path: Path) -> dict[str, str]:
    values: dict[str, str] = {}
    if not path.exists():
        return values
    for line in path.read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        values[key.strip()] = value.strip().strip("'\"")
    return values


def default_executable() -> list[str]:
    # The binary is signalled directly: `uv run` in between would add a parent whose
    # signal forwarding is not verified.
    venv_bin = REPO_ROOT / ".venv" / "bin" / "lerobot-rollout"
    if venv_bin.exists():
        return [str(venv_bin)]
    found = shutil.which("lerobot-rollout")
    return [found] if found else ["lerobot-rollout"]


class RolloutRunner:
    holds_cameras = True

    def __init__(
        self,
        *,
        executable: Sequence[str] | None = None,
        env: dict[str, str] | None = None,
        data_dir: Path | None = None,
        log_dir: Path | None = None,
        callback: ProgressCallback | None = None,
        dry_run: bool = False,
        fps: int = 30,
        sigint_grace_s: float = 15.0,
        sigterm_grace_s: float = 5.0,
        exit_margin_s: float = 60.0,
        camera_hub: CameraHub | None = None,
        stop_at_home: bool = True,
        prewarm: bool = False,
        zygote_target: str | None = None,
        zygote_python: str | None = None,
        keep_rollouts: int | None = KEEP_ROLLOUTS,
    ) -> None:
        """env: values for FOLLOWER_PORT etc.; defaults to .env overlaid by os.environ.

        sigint_grace_s: how long a SIGINT'd process gets to return the arm home and exit.
        exit_margin_s: wall-clock allowance beyond skill.duration_s (startup, homing, save)
        before the process is treated as hung and escalated.
        camera_hub: when set, it releases the camera before each rollout and relays the
        rollout's Foxglove image stream; the rollout then runs with the Foxglove display on.
        stop_at_home: with a camera_hub, end the rollout once the arm has done its move and is
        back at its start pose (brain.home_watch), instead of waiting out skill.duration_s.
        prewarm: keep one brain/rollout_zygote.py process with lerobot already imported and
        hand it the next rollout's arguments, which saves the import time of each rollout.
        zygote_target / zygote_python: the entry point and interpreter it uses (tests).
        keep_rollouts: after each run, delete all but this many newest recordings in data_dir
        (None keeps everything).
        """
        self.executable = list(executable) if executable else default_executable()
        self.env = env if env is not None else {**_read_dotenv(REPO_ROOT / ".env"), **os.environ}
        self.data_dir = data_dir or REPO_ROOT / "data" / "rollouts"
        self.log_dir = log_dir or REPO_ROOT / "logs"
        self.callback = callback
        self.dry_run = dry_run
        self.fps = fps
        self.sigint_grace_s = sigint_grace_s
        self.sigterm_grace_s = sigterm_grace_s
        self.exit_margin_s = exit_margin_s
        self.camera_hub = camera_hub
        self.stop_at_home = stop_at_home
        self.last_timing: dict[str, float] = {}
        self.keep_rollouts = keep_rollouts
        self.prewarm = prewarm and not dry_run
        self.zygote_target = zygote_target
        venv_python = Path(self.executable[0]).with_name("python")
        self.zygote_python = zygote_python or (str(venv_python) if venv_python.exists() else sys.executable)
        self._zygote: subprocess.Popen | None = None
        self._zygote_ready = threading.Event()
        self._zygote_lock = threading.Lock()
        if self.prewarm:
            atexit.register(self.close)
            self._spawn_zygote()

    # Warm start

    def _spawn_zygote(self) -> None:
        with self._zygote_lock:
            if self._zygote is not None and self._zygote.poll() is None:
                return
            argv = [self.zygote_python, str(Path(__file__).with_name("rollout_zygote.py"))]
            if self.zygote_target:
                argv.append(self.zygote_target)
            try:
                proc = subprocess.Popen(
                    argv, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                    text=True, bufsize=1, start_new_session=True,
                )
            except OSError:
                return
            ready = self._zygote_ready = threading.Event()
            self._zygote = proc

        def wait_ready() -> None:
            from brain.rollout_zygote import READY_LINE

            for line in proc.stdout:  # type: ignore[union-attr]
                if line.strip() == READY_LINE:
                    ready.set()
                    return

        threading.Thread(target=wait_ready, name="rollout-zygote", daemon=True).start()

    def _take_zygote(self) -> subprocess.Popen | None:
        """The warm process if it is ready; otherwise None (and a stale one is killed)."""
        with self._zygote_lock:
            proc, ready = self._zygote, self._zygote_ready
            self._zygote = None
        if proc is None:
            return None
        if proc.poll() is None and ready.is_set():
            return proc
        proc.kill()
        return None

    def _prune_recordings(self) -> None:
        if self.keep_rollouts is None or not self.data_dir.is_dir():
            return
        runs = sorted(
            (d for d in self.data_dir.iterdir() if d.is_dir() and _ROLLOUT_DIR_RE.match(d.name)),
            key=lambda d: d.stat().st_mtime,
        )
        for old in runs[: max(0, len(runs) - self.keep_rollouts)]:
            shutil.rmtree(old, ignore_errors=True)

    def close(self) -> None:
        with self._zygote_lock:
            proc, self._zygote = self._zygote, None
        if proc is not None and proc.poll() is None:
            proc.kill()

    def _emit(self, kind: str, **data) -> None:
        if self.callback:
            self.callback(kind, data)

    def _cameras_arg(self) -> str:
        e = self.env
        cam = (
            f"width: {e.get('CAM_W', '640')}, height: {e.get('CAM_H', '480')}, "
            f"fps: {e.get('CAM_FPS', '30')}, fourcc: {e.get('CAM_FOURCC', 'MJPG')}"
        )
        return (
            "{wrist: {type: opencv, index_or_path: " + e.get("WRIST_CAM", "0") + ", " + cam + "}, "
            "top: {type: opencv, index_or_path: " + e.get("TOP_CAM", "2") + ", " + cam + "}}"
        )

    def build_command(self, skill: Skill, stamp: str) -> tuple[list[str], Path]:
        """Returns (argv, dataset_root). Requires skill.checkpoint."""
        e = self.env
        root = self.data_dir / f"{skill.id}_{stamp}"
        # lerobot-rollout rejects repo names that do not start with "rollout_".
        repo_id = f"local/rollout_claudeo_bisio_{skill.id}_{stamp}"
        argv = [
            *self.executable,
            "--strategy.type=episodic",
            f"--policy.path={skill.checkpoint}",
            "--robot.type=so101_follower",
            f"--robot.port={e.get('FOLLOWER_PORT', 'UNSET')}",
            f"--robot.id={e.get('FOLLOWER_ID', 'follower_cb')}",
            f"--robot.cameras={self._cameras_arg()}",
            f"--task={skill.task}",
            f"--fps={self.fps}",
            # Propagated to --dataset.episode_time_s by the episodic strategy.
            f"--duration={skill.duration_s:g}",
            f"--dataset.repo_id={repo_id}",
            f"--dataset.root={root}",
            f"--dataset.single_task={skill.task}",
            f"--dataset.fps={self.fps}",
            "--dataset.num_episodes=1",
            "--dataset.reset_time_s=0",
            "--dataset.video=false",
            "--dataset.push_to_hub=false",
            # Keeps the root deterministic: otherwise the repo_id (not the root) gets a suffix.
            "--dataset.no_stamp=true",
            *self._display_args(),
            "--play_sounds=false",
            *skill.rollout_args,
        ]
        return argv, root

    def _display_args(self) -> list[str]:
        if self.camera_hub is None:
            return ["--display_data=false"]
        # The episodic control loop reads display_compressed_images directly, so JPEG
        # compression must be requested explicitly, not left to the ip/port default.
        return [
            "--display_data=true",
            "--display_mode=foxglove",
            f"--display_ip={self.camera_hub.foxglove_host}",
            f"--display_port={self.camera_hub.foxglove_port}",
            "--display_compressed_images=true",
        ]

    def run(self, skill: Skill, cancel: threading.Event) -> RunResult:
        if skill.checkpoint is None or not skill.checkpoint.exists():
            return RunResult(ok=False, duration_s=0.0, error=f"skill {skill.id} has no trained checkpoint")
        stamp = time.strftime("%Y%m%d_%H%M%S")
        argv, root = self.build_command(skill, stamp)
        if self.dry_run:
            print(shlex.join(argv))
            return RunResult(ok=True, duration_s=0.0)

        if self.camera_hub is None:
            return self._run_process(skill, cancel, argv, root, stamp)
        self.camera_hub.release_for_rollout()
        self._emit("camera_released")
        try:
            return self._run_process(skill, cancel, argv, root, stamp)
        finally:
            self.camera_hub.resume_after_rollout()
            self._emit("camera_resumed")

    def _run_process(
        self, skill: Skill, cancel: threading.Event, argv: list[str], root: Path, stamp: str
    ) -> RunResult:
        self.log_dir.mkdir(parents=True, exist_ok=True)
        self.data_dir.mkdir(parents=True, exist_ok=True)
        log_path = self.log_dir / f"rollout_{stamp}.log"
        marks: dict[str, float] = {}
        t0 = time.monotonic()
        self.last_timing = {}

        proc = self._take_zygote() if self.prewarm else None
        warm = False
        if proc is not None:
            try:
                assert proc.stdin is not None
                proc.stdin.write(json.dumps(["lerobot-rollout", *argv[len(self.executable):]]) + "\n")
                proc.stdin.close()
                warm = True
            except (OSError, ValueError):
                proc.kill()
                proc = None
        if proc is None:
            try:
                # New session: a terminal Ctrl-C must not reach the child, because a second
                # SIGINT makes lerobot exit at once and skips the return-home move.
                proc = subprocess.Popen(
                    argv,
                    stdin=subprocess.DEVNULL,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.STDOUT,
                    text=True,
                    bufsize=1,
                    start_new_session=True,
                )
            except OSError as exc:
                return RunResult(ok=False, duration_s=0.0, error=f"could not start {argv[0]}: {exc}")
        self._emit("spawned", pid=proc.pid, log=str(log_path), dataset_root=str(root), warm=warm)

        def pump() -> None:
            with log_path.open("w") as log:
                log.write(f"# {shlex.join(argv)}\n")
                for line in proc.stdout:  # type: ignore[union-attr]
                    log.write(line)
                    log.flush()
                    for kind, needle in _MARKERS:
                        if kind not in marks and needle in line:
                            marks[kind] = time.monotonic()
                            data = {"t_since_spawn_s": marks[kind] - t0}
                            self._emit(kind, **data)

        reader = threading.Thread(target=pump, daemon=True)
        reader.start()

        cancelled = False
        home_stop = False
        error: str | None = None
        deadline = t0 + skill.duration_s + self.exit_margin_s
        state_of = getattr(self.camera_hub, "latest_state", None) if self.stop_at_home else None
        watch = HomeWatch() if callable(state_of) else None
        last_seq = 0
        while proc.poll() is None:
            if self.prewarm and "loop_ended" in marks:
                # The arm is only homing now: import the next rollout while it does.
                self._spawn_zygote()
            if cancel.wait(0.05):
                cancelled = True
                self._stop(proc)
                break
            if watch is not None and "control_running" in marks and "loop_ended" not in marks:
                state = state_of()
                if state is not None and state[2] != last_seq:
                    last_seq = state[2]
                    if watch.update(state[1], state[0]):
                        home_stop = True
                        self._emit("home_reached", t_since_control_s=time.monotonic() - marks["control_running"])
                        self._stop(proc)
                        break
            if time.monotonic() > deadline:
                error = f"rollout still running {self.exit_margin_s:g}s after its duration; stopping it"
                self._stop(proc)
                break
        proc.wait()
        reader.join(timeout=5)
        if self.prewarm:
            self._spawn_zygote()
        self._prune_recordings()
        wall = time.monotonic() - t0
        code = proc.returncode

        if "control_running" in marks:
            self.last_timing["startup_s"] = marks["control_running"] - t0
        if "control_running" in marks and "loop_ended" in marks:
            self.last_timing["control_s"] = marks["loop_ended"] - marks["control_running"]
        if "returning_home" in marks and "finished" in marks:
            self.last_timing["home_to_finish_s"] = marks["finished"] - marks["returning_home"]
        self.last_timing["wall_s"] = wall
        self._emit("exited", returncode=code, **self.last_timing)

        dataset_root = str(root) if (root / "meta" / "info.json").exists() else None
        if cancelled:
            return RunResult(ok=False, duration_s=wall, cancelled=True, dataset_root=dataset_root)
        ok = code == 0 and error is None
        if error is None and code != 0:
            error = f"lerobot-rollout exited with code {code} (log: {log_path})"
        if ok and "control_running" not in marks:
            ok, error = False, f"no control loop observed in the log (log: {log_path})"
        control_s = self.last_timing.get("control_s")
        if ok and not home_stop and control_s is not None and control_s < _MIN_DURATION_FRACTION * skill.duration_s:
            ok = False
            error = f"control loop ran {control_s:.1f}s of {skill.duration_s:g}s"
        return RunResult(ok=ok, duration_s=wall, error=error, dataset_root=dataset_root)

    def _stop(self, proc: subprocess.Popen) -> None:
        """SIGINT (arm returns home, then torque off), then SIGTERM, then SIGKILL."""
        for sig, grace in ((signal.SIGINT, self.sigint_grace_s), (signal.SIGTERM, self.sigterm_grace_s)):
            self._emit("stop_signal", signal=sig.name)
            print(f"[runner] sending {sig.name} to pid {proc.pid}", file=sys.stderr)
            try:
                proc.send_signal(sig)
            except ProcessLookupError:
                return
            try:
                proc.wait(timeout=grace)
                self._emit("stopped", signal=sig.name)
                return
            except subprocess.TimeoutExpired:
                print(f"[runner] pid {proc.pid} still alive {grace:g}s after {sig.name}", file=sys.stderr)
        self._emit("stop_signal", signal="SIGKILL")
        print(f"[runner] sending SIGKILL to pid {proc.pid}", file=sys.stderr)
        proc.kill()
