"""Run the diffusion_full_tower controller on a real SO-101 follower.

The controller plans the whole tower from one top-camera frame and the joint
readings, then a small conditional DDIM model adds joint corrections every
eight frames. Only the top camera is used, and only at the start.

    uv run --with mujoco==3.3.7 --with scipy==1.18.1 python tools/rollout_full_tower.py \
        --port /dev/ttyACM0 --id follower_cb --top-cam 2 --dry-run

Without --dry-run the arm moves after a confirmation prompt. Ctrl-C stops the
run, returns the arm to its start pose and disables torque.
"""

import argparse
import json
import signal
import sys
import time
from pathlib import Path

import numpy as np

JOINTS = ('shoulder_pan', 'shoulder_lift', 'elbow_flex', 'wrist_flex', 'wrist_roll', 'gripper')
FPS = 30
# The simulated and offline evaluations of this controller run 445 frames.
EPISODE_FRAMES = 445
DEFAULT_BUNDLE = Path(__file__).resolve().parents[1] / 'outputs' / 'diffusion_full_tower'


def load_runtime(bundle):
    runtime = bundle / 'runtime'
    if not (runtime / 'reference_diffusion.py').is_file():
        sys.exit(f'No runtime/reference_diffusion.py under {bundle}')
    sys.path.insert(0, str(runtime))
    from full_tower import FullTower
    from reference_diffusion import Controller
    calibration = json.loads((runtime / 'scene-calibration.json').read_text())
    # Builds the MuJoCo model only for kinematics; no renderer is created.
    return Controller, FullTower(calibration), calibration


def connect_robot(args):
    from lerobot.cameras.opencv.configuration_opencv import OpenCVCameraConfig
    from lerobot.robots.so_follower.config_so_follower import SO101FollowerConfig
    from lerobot.robots.utils import make_robot_from_config

    index = int(args.top_cam) if str(args.top_cam).isdigit() else args.top_cam
    camera = OpenCVCameraConfig(index_or_path=index, fps=args.cam_fps, width=args.cam_w,
                                height=args.cam_h, fourcc=args.cam_fourcc, warmup_s=args.cam_warmup)
    config = SO101FollowerConfig(port=args.port, id=args.id, cameras={'top': camera},
                                 max_relative_target=args.max_step_deg)
    robot = make_robot_from_config(config)
    robot.connect()
    return robot


def read_state(robot):
    positions = robot.bus.sync_read('Present_Position', num_retry=robot.config.num_read_retries)
    return np.array([positions[name] for name in JOINTS], dtype=np.float32)


def send(robot, target):
    robot.send_action({f'{name}.pos': float(value) for name, value in zip(JOINTS, target, strict=True)})


def top_frame(robot, settle_s):
    # Drop frames captured while the camera exposure was still settling.
    deadline = time.monotonic() + settle_s
    image = robot.cameras['top'].async_read()
    while time.monotonic() < deadline:
        image = robot.cameras['top'].async_read()
    return np.asarray(image)


def plan_offline(Controller, tower, args, image, state):
    """Run the controller against an ideal arm that reaches every command, to catch unreachable waypoints."""
    controller = Controller(tower, args.weights, args.gain)
    controller.reset(image, state, args.seed, real=True)
    simulated = state.astype(np.float64).copy()
    targets = []
    for _ in range(args.frames):
        target, _ = controller.action(simulated.astype(np.float32))
        targets.append(target)
        simulated = target
    return controller.reference, np.asarray(targets)


def describe(reference, targets, calibration):
    centres = reference.centers[:, :2]
    nearest = min(calibration['episodes'].items(),
                  key=lambda item: np.linalg.norm(centres - np.asarray(item[1]['cube_xy'])))
    distance = 1000 * np.linalg.norm(centres - np.asarray(nearest[1]['cube_xy']), axis=1)
    print('Cubes found on the table plane (m), in the order the controller uses them:')
    for role, xy in zip(('first pick', 'base', 'second pick'), centres, strict=True):
        print(f'  {role:14s} x={xy[0]:.3f} y={xy[1]:.3f}')
    print(f'Closest calibration template: episode {nearest[0]}, offsets {np.round(distance, 1)} mm')
    print('Assumed cube yaw (deg, from that template):', np.round(np.rad2deg(reference.rotations), 1))
    print('Planned command range per joint (min / max):')
    for name, low, high in zip(JOINTS, targets.min(0), targets.max(0), strict=True):
        print(f'  {name:14s} {low:8.1f} {high:8.1f}')


def move_smoothly(robot, start, end, seconds):
    steps = max(1, int(seconds * FPS))
    for frame in range(1, steps + 1):
        progress = frame / steps
        blend = progress * progress * (3 - 2 * progress)
        send(robot, start + blend * (end - start))
        time.sleep(1 / FPS)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--bundle', type=Path, default=DEFAULT_BUNDLE)
    parser.add_argument('--weights', type=Path, default=Path('reference-real-model-1000/weights.pt'),
                        help='relative to --bundle unless absolute')
    parser.add_argument('--gain', type=float, default=.65, help='scale on the learned correction (0 = geometric only)')
    parser.add_argument('--seed', type=int, default=0, help='DDIM noise seed')
    parser.add_argument('--frames', type=int, default=EPISODE_FRAMES)
    parser.add_argument('--hold-s', type=float, default=1.0, help='hold the last command before returning')
    parser.add_argument('--return-s', type=float, default=3.0, help='duration of the move back to the start pose')
    parser.add_argument('--port', required=True)
    parser.add_argument('--id', required=True)
    parser.add_argument('--top-cam', required=True, help='V4L2 index or /dev/videoN of the overhead camera')
    parser.add_argument('--cam-w', type=int, default=640)
    parser.add_argument('--cam-h', type=int, default=480)
    parser.add_argument('--cam-fps', type=int, default=30)
    parser.add_argument('--cam-fourcc', default='MJPG')
    parser.add_argument('--cam-warmup', type=int, default=3)
    parser.add_argument('--settle-s', type=float, default=1.0)
    parser.add_argument('--max-step-deg', type=float, default=10.0,
                        help='lerobot max_relative_target: per-command cap on joint motion')
    parser.add_argument('--dry-run', action='store_true', help='detect and plan only; the arm does not move')
    parser.add_argument('--yes', action='store_true', help='skip the confirmation prompt')
    parser.add_argument('--log-dir', type=Path, default=Path('logs/full_tower'))
    args = parser.parse_args()
    if not args.weights.is_absolute():
        args.weights = args.bundle / args.weights

    import cv2
    import torch
    torch.set_num_threads(1)
    Controller, tower, calibration = load_runtime(args.bundle)

    robot = connect_robot(args)
    run_dir = args.log_dir / time.strftime('%Y%m%d_%H%M%S')
    run_dir.mkdir(parents=True, exist_ok=True)
    start_pose = None
    stop = {'requested': False}
    try:
        image = top_frame(robot, args.settle_s)
        state = read_state(robot)
        start_pose = state.copy()
        cv2.imwrite(str(run_dir / 'top_start.jpg'), cv2.cvtColor(image, cv2.COLOR_RGB2BGR))
        print(f'Top frame {image.shape[1]}x{image.shape[0]} saved to {run_dir / "top_start.jpg"}')
        print('Start state:', np.round(state, 1))
        if image.shape[:2] != (480, 640):
            print('WARNING: the controller was calibrated on 640x480 top frames')
        try:
            reference, targets = plan_offline(Controller, tower, args, image, state)
        except ValueError as error:
            print(f'Planning failed: {error}')
            return 1
        describe(reference, targets, calibration)
        if args.dry_run:
            print('Dry run: the arm was not moved.')
            return 0
        if not args.yes and input('Move the arm? Type "yes": ').strip().lower() != 'yes':
            print('Not moving.')
            return 0

        signal.signal(signal.SIGINT, lambda *_: stop.update(requested=True))
        controller = Controller(tower, args.weights, args.gain)
        controller.reset(image, read_state(robot), args.seed, real=True)
        log = (run_dir / 'frames.jsonl').open('w')
        period = 1 / FPS
        next_tick = time.perf_counter()
        last = read_state(robot)
        outcome = 'complete'
        for index in range(args.frames):
            if stop['requested']:
                outcome = 'stopped'
                break
            try:
                state = read_state(robot)
                target, correction = controller.action(state)
                send(robot, target)
            except Exception as error:  # noqa: BLE001 - any failure must still return the arm
                outcome = f'failed: {type(error).__name__}: {error}'
                break
            last = target
            log.write(json.dumps({'frame': index, 'segment': int(controller.reference.segment),
                                  'state': state.tolist(), 'command': target.tolist(),
                                  'correction': correction.tolist()}) + '\n')
            next_tick += period
            delay = next_tick - time.perf_counter()
            if delay > 0:
                time.sleep(delay)
            else:
                next_tick = time.perf_counter()
        log.close()
        print(f'Run {outcome} at segment {controller.reference.segment}/16')
        if not stop['requested']:
            time.sleep(args.hold_s)
        signal.signal(signal.SIGINT, signal.default_int_handler)
        print('Returning to the start pose')
        try:
            last = read_state(robot)
        except Exception:  # noqa: BLE001 - fall back to the last command
            pass
        move_smoothly(robot, np.asarray(last, dtype=np.float64), start_pose.astype(np.float64), args.return_s)
        (run_dir / 'result.json').write_text(json.dumps({
            'outcome': outcome, 'weights': str(args.weights), 'gain': args.gain, 'seed': args.seed,
            'segment_reached': int(controller.reference.segment), 'cube_xy': reference.centers[:, :2].tolist(),
        }, indent=2) + '\n')
        return 0
    finally:
        robot.disconnect()
        tower.close()


if __name__ == '__main__':
    sys.exit(main())
