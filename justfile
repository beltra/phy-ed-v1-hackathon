# Mosaico hackathon prep: `just` lists recipes. Values come from .env (see .env.example).
set dotenv-load

# MJPG: two uncompressed 640x480@30 streams on one USB 2.0 hub tear frames.
# warmup_s doubles as the first-frame timeout; the Logi C270 can take over 1 s to deliver one.
cam_args := ', warmup_s: ' + env('CAM_WARMUP_S', '3') + ', width: ' + env('CAM_W', '640') + ', height: ' + env('CAM_H', '480') + ', fps: ' + env('CAM_FPS', '30') + ', fourcc: ' + env('CAM_FOURCC', 'MJPG') + '}'
cams := '{wrist: {type: opencv, index_or_path: ' + env('WRIST_CAM', '0') + cam_args + ', top: {type: opencv, index_or_path: ' + env('TOP_CAM', '2') + cam_args + '}'
follower := '--robot.type=so101_follower --robot.port=' + env('FOLLOWER_PORT', 'UNSET') + ' --robot.id=' + env('FOLLOWER_ID', 'follower_cb')
leader := '--teleop.type=so101_leader --teleop.port=' + env('LEADER_PORT', 'UNSET') + ' --teleop.id=' + env('LEADER_ID', 'leader_cb')
team := env('TEAM', 'claudeo_bisio')

default:
    @just --list

# install everything (uv, just, python env); safe to re-run
setup:
    bash scripts/bootstrap.sh

# check the machine is ready
doctor:
    bash scripts/doctor.sh

# --- hardware -----------------------------------------------------------------

# which serial port is which arm (unplug when asked)
find-port:
    uv run lerobot-find-port

# list cameras and their indexes
find-cameras:
    uv run lerobot-find-cameras opencv

# Linux: give access to the arm ports (asks for your password; lasts until re-plug)
ports-permission:
    sudo chmod 666 "$FOLLOWER_PORT" "$LEADER_PORT"

# calibrate follower then leader (middle of range, Enter, then each joint to both end stops)
calibrate:
    uv run lerobot-calibrate {{follower}}
    uv run lerobot-calibrate {{leader}}

# check calibration files: every joint needs a wide range_min..range_max gap
check-calibration:
    uv run python tools/check_calibration.py

# print the camera spec the recipes use
cams:
    @echo "{{cams}}"

# leader drives follower, with camera view
teleop:
    uv run lerobot-teleoperate {{follower}} --robot.cameras="{{cams}}" {{leader}} --display_data=true

# --- data ---------------------------------------------------------------------

# record: just record <task_slug> "<task sentence>" [episodes] [episode_s] [reset_s] [extra lerobot args...]
record task sentence episodes="50" episode_s="22" reset_s="10" *extra:
    uv run lerobot-record {{follower}} --robot.cameras="{{cams}}" {{leader}} \
      --display_data=true --play_sounds=false \
      --dataset.repo_id=local/{{team}}_{{task}} --dataset.root=data/{{team}}_{{task}} \
      --dataset.single_task="{{sentence}}" --dataset.num_episodes={{episodes}} \
      --dataset.episode_time_s={{episode_s}} --dataset.reset_time_s={{reset_s}} \
      --dataset.video=false --dataset.push_to_hub=false {{extra}}

# check a dataset against the data-bonus rules
validate dataset *args:
    uv run python tools/validate_dataset.py {{dataset}} {{args}}

# validate, then ingest: one sequence per episode, <name>_episode_NNNNNN (name must start with the team)
# meta is merged over {team, dataset, recorded_at, recorder}; LeRobot timestamps are relative, so recorded_at matters
ingest dataset name meta="{}": (validate dataset)
    #!/usr/bin/env bash
    set -euo pipefail
    case "{{name}}" in {{team}}_*) ;; *) echo "name must start with {{team}}_ (Mosaico is shared by all teams)"; exit 1;; esac
    META=$(uv run python -c 'import json,sys,os,socket,datetime as d; p=sys.argv[1]; m=json.loads(sys.argv[2]); t=os.path.getmtime(os.path.join(p,"meta/info.json")); print(json.dumps({"team":"{{team}}","dataset":os.path.basename(os.path.normpath(p)),"recorded_at":d.datetime.fromtimestamp(t).astimezone().isoformat(),"recorder":socket.gethostname(),**m}))' "{{dataset}}" '{{meta}}')
    echo "metadata: $META"
    uv run mosaico inject lerobot --name {{name}} --metadata "$META" {{dataset}}

# list our sequences in Mosaico
sequences:
    uv run mosaico sequence ls | grep -i {{team}} || true

# convert a video LeRobot dataset to PNG-in-parquet (what Mosaico ingests)
to-images src dst *args:
    uv run python tools/video_to_images.py {{src}} {{dst}} {{args}}

# --- training -----------------------------------------------------------------

# train ACT locally: just train <dataset_dir> <run_name> [steps] [batch]
train dataset run steps="20000" batch="8" *extra:
    uv run lerobot-train --dataset.repo_id=local/$(basename {{dataset}}) --dataset.root={{dataset}} \
      --policy.type=act --policy.device=$(uv run python -c "import torch;print('cuda' if torch.cuda.is_available() else 'mps' if torch.backends.mps.is_available() else 'cpu')") \
      --policy.push_to_hub=false --batch_size={{batch}} --steps={{steps}} --save_freq=5000 \
      --output_dir=outputs/train/{{run}} --job_name={{run}} {{extra}}

# run a trained policy for N recorded eval episodes (lerobot 0.7: lerobot-record no longer takes --policy;
# lerobot-rollout requires dataset names starting with rollout_; LeRobotDataset.create refuses an
# existing root, so every run writes to a new timestamped folder)
run-policy policy task sentence episodes="3" episode_s="30" reset_s="15" *extra:
    uv run lerobot-rollout --strategy.type=episodic --policy.path={{policy}} \
      {{follower}} --robot.cameras="{{cams}}" {{leader}} --display_data=true --play_sounds=false \
      --dataset.repo_id=local/rollout_eval_{{team}}_{{task}} --dataset.root=data/rollout_eval_{{team}}_{{task}}_$(date +%Y%m%d_%H%M%S) \
      --dataset.single_task="{{sentence}}" --dataset.num_episodes={{episodes}} \
      --dataset.episode_time_s={{episode_s}} --dataset.reset_time_s={{reset_s}} \
      --dataset.video=false --dataset.push_to_hub=false {{extra}}

# policy idles until /start on stdin (/stop, /reset): the hook a voice brain can drive
rollout-interactive policy sentence:
    uv run lerobot-rollout --strategy.type=base --interactive=true --policy.path={{policy}} \
      {{follower}} --robot.cameras="{{cams}}" --task="{{sentence}}" --display_data=true

# human-in-the-loop corrections with the leader arm (DAgger): improves a weak policy fast
dagger policy task sentence episodes="20":
    uv run lerobot-rollout --strategy.type=dagger --strategy.num_episodes={{episodes}} --policy.path={{policy}} \
      {{follower}} --robot.cameras="{{cams}}" {{leader}} \
      --dataset.repo_id=local/rollout_{{team}}_{{task}}_dagger --dataset.root=data/rollout_{{team}}_{{task}}_dagger_$(date +%Y%m%d_%H%M%S) \
      --dataset.single_task="{{sentence}}" --dataset.video=false --dataset.push_to_hub=false

# --- cloud box ----------------------------------------------------------------

# push a dataset to the cloud box: just push data/claudeo_bisio_toys
push dataset:
    ssh $CLOUD 'mkdir -p ~/data'
    rsync -avhP {{dataset}}/ $CLOUD:~/data/$(basename {{dataset}})/

# pull a trained run back: just pull act_toys
pull run:
    mkdir -p outputs/train/{{run}}
    rsync -avhP $CLOUD:~/outputs/train/{{run}}/ outputs/train/{{run}}/

# --- local Mosaico rehearsal stack -------------------------------------------

# start postgres + mosaicod on localhost:6726 and a `local` CLI profile
mosaico-up:
    docker compose -f infra/compose.yml up -d
    uv run mosaico profile ls | grep -q local || uv run mosaico profile add local --no-interactive --host localhost

mosaico-down:
    docker compose -f infra/compose.yml down

# end-to-end rehearsal on a public SO-101 dataset (download, convert, validate, ingest, short train)
dryrun episodes="5" steps="3000":
    bash scripts/dryrun.sh {{episodes}} {{steps}}
