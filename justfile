# phy-ed-v1-hackathon: `just` lists recipes. Values come from .env (see .env.example).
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

# diffusion_full_tower: geometric tower plan from one top frame plus learned DDIM corrections.
# Not a LeRobot policy; mujoco and scipy are needed for its kinematics and are not in the venv.
# Pass --dry-run first: it detects the cubes and plans without moving the arm.
rollout-full-tower *flags:
    uv run --with mujoco==3.3.7 --with scipy==1.18.1 python tools/rollout_full_tower.py \
      --port={{env('FOLLOWER_PORT', 'UNSET')}} --id={{env('FOLLOWER_ID', 'follower_cb')}} \
      --top-cam={{env('TOP_CAM', '2')}} --cam-w={{env('CAM_W', '640')}} --cam-h={{env('CAM_H', '480')}} \
      --cam-fps={{env('CAM_FPS', '30')}} {{flags}}

# Diffusion Policy with the first two arm commands of each plan blended into the previous plan.
# Needs PYTHONPATH and TORCH_HOME pointing at the diffusion bundle (diffusers is not in the venv).
rollout-diffusion-blended policy sentence:
    uv run python tools/rollout_diffusion_blended.py --strategy.type=base --interactive=true --inference.type=sync \
      --policy.path="{{policy}}" {{follower}} --robot.cameras="{{cams}}" --task="{{sentence}}" --display_data=true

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

# --- interactive rollouts, one recipe per arm policy ----------------------------
# Each starts the policy at once (it sends /start itself); /subtask <text> changes the instruction,
# /reset holds at the start pose (type /start to go again), /stop quits. Ctrl-C once returns the arm home, then disables torque.
# No time limit (--duration=0): a run lasts until /reset, /stop or Ctrl-C. push_tower is the
# exception: it runs once for a fixed time, returns the arm to its start pose and exits.
# step: a checkpoint folder name (e.g. 006000, last) or "latest" = highest numbered one present.

# SmolVLA was fine-tuned with the cameras renamed; lerobot-rollout checks camera names before the
# checkpoint's own rename step, so the map must also be passed here. ~/.cache/huggingface/hub is a
# link to an unmounted drive, hence the local offline cache.

_rollout run step task duration="0" kind="act" mode="interactive":
    #!/usr/bin/env bash
    set -euo pipefail
    # --display_data spawns the Rerun viewer by name; it lives in the venv, which uv run would
    # have put on PATH.
    export PATH="$PWD/.venv/bin:$PATH"
    base=outputs/train/{{run}}
    [ -d "$base/checkpoints" ] && base=$base/checkpoints
    if [ "{{step}}" = latest ]; then
        dir=$(ls -d "$base"/[0-9]*/ 2>/dev/null | sort | tail -1 || true); dir=${dir%/}
    else
        dir=$base/{{step}}
    fi
    ckpt=$dir/pretrained_model
    [ -f "$ckpt/config.json" ] || { echo "no checkpoint for {{run}} step {{step}} in outputs/train (not pulled to this laptop yet?)"; exit 1; }
    echo "policy: $ckpt"
    echo "task:   {{task}}"
    extra=()
    if [ "{{mode}}" = interactive ]; then extra+=(--interactive=true); fi
    if [ "{{kind}}" = vla ]; then
        extra+=(--rename_map='{"observation.images.top": "observation.images.camera1", "observation.images.wrist": "observation.images.camera2"}')
    fi
    # A camera that misses its first frame within warmup_s fails connect() before the policy runs
    # (the C270 on a shared USB 2.0 hub sometimes does), so only that error is retried.
    warmup_ms=$(( ${CAM_WARMUP_S:-3} * 1000 ))
    log=$(mktemp)
    trap 'rm -f "$log"' EXIT
    for attempt in 1 2 3; do
        set +e
        if [ "{{mode}}" = interactive ]; then
            # Interactive mode idles until /start: send it, then pass the terminal through so
            # /subtask, /reset and /stop still work (EOF on stdin would end the session).
            exec 3< <(printf '/start\n'; exec cat)
            feeder=$!
        else
            exec 3</dev/null
            feeder=
        fi
        HF_HUB_CACHE=$HOME/.cache/huggingface/hub_local HF_HUB_OFFLINE=1 .venv/bin/lerobot-rollout \
          --strategy.type=base --policy.path="$ckpt" \
          {{follower}} --robot.cameras="{{cams}}" --task="{{task}}" \
          --fps=30 --duration={{duration}} --display_data=true --play_sounds=false "${extra[@]}" \
          <&3 2> >(exec tee -i "$log" >&2)
        code=$?
        # tee ignores Ctrl-C so the rollout can still log while it drives the arm home.
        exec 3<&-
        [ -n "$feeder" ] && kill "$feeder" 2>/dev/null
        set -e
        if [ "$code" -ne 0 ] && grep -q "Timed out waiting for frame from camera .* after ${warmup_ms} ms" "$log"; then
            echo ">>> camera did not start (attempt $attempt of 3); retrying in 2 s"
            sleep 2
            continue
        fi
        exit "$code"
    done
    echo ">>> camera failed to start 3 times; check the USB connections (just find-cameras)"
    exit 1

# VLA: whole cube tower in one go (single steps: /subtask Place the right cube on the centre cube | Place the left cube on the tower)
cube_tower_vla step="latest":
    just _rollout smolvla_cube_tower {{step}} "Stack the right cube then the left cube on the centre cube" 0 vla

# VLA: one model for all figurines; switch with /subtask Pick up the snowman and put it in the box | Pick up santa and put it in the box
figurines_vla task="Pick up the reindeer and put it in the box" step="latest":
    just _rollout smolvla_figurines_t3 {{step}} "{{task}}" 0 vla

# ACT, fixed: snowman recorded at almost the same start spot every episode; place it there
fig_snowman_fixed step="030000":
    just _rollout act_pick_snowman_fixed_aug {{step}} "Pick up the snowman and put it in the box" 0

# ACT, fixed: reindeer at its recorded start spot (still training on the box, pull it first)
fig_reindeer_fixed step="latest":
    just _rollout act_pick_reindeer_fixed_aug {{step}} "Pick up the reindeer and put it in the box" 0

# ACT, figurines anywhere (the checkpoints skills.yaml uses)
fig_snowman step="030000":
    just _rollout act_pick_snowman_t3_dagger1 {{step}} "Pick up the snowman and put it in the box" 0

fig_reindeer step="030000":
    just _rollout act_pick_reindeer_t3_aug {{step}} "Pick up the reindeer and put it in the box" 0

fig_santa step="030000":
    just _rollout act_pick_santa_t3_aug {{step}} "Pick up santa and put it in the box" 0

# ACT, fixed cube positions: act1 right cube onto the centre cube (from three loose cubes)
cube_act1 step="020000":
    just _rollout act_cube_act1 {{step}} "Place the next cube on the tower" 0

# ACT, fixed cube positions: act2 left cube on top (from the act1 stack)
cube_act2 step="020000":
    just _rollout act_cube_act2 {{step}} "Place the next cube on the tower" 0

# ACT with temporal ensembling: pushes the built tower 1 cm once (12 s), returns home, exits.
# gripfix copy: the push demos never moved the gripper (state std 0.0146), so any other gripper
# reading exploded after normalisation; that std is set to 1000, weights unchanged.
push_tower step="005000":
    just _rollout act_cube_push_v2_trim_hold_ft_te_gripfix {{step}} "Push the cube tower forward 1 cm" 12 act once

# ACT peg-in-hole, temporal-ensembling copy (plain one: just pegs_plain)
pegs step="040000":
    just _rollout act_pegs_cube_te {{step}} "Place the rectangle on the pegs" 0

pegs_plain step="040000":
    just _rollout act_pegs_cube {{step}} "Place the rectangle on the pegs" 0

# ACT peg-in-hole generalized: act_pegs_cube 40k fine-tuned 20k on pegs_cube + pegs_cube_var
# (wider rectangle start positions), temporal-ensembling copy (plain one: just pegs_gen_plain)
pegs_gen step="020000":
    just _rollout act_pegs_cube_all_ft_te {{step}} "Place the rectangle on the pegs" 0

pegs_gen_plain step="020000":
    just _rollout act_pegs_cube_all_ft {{step}} "Place the rectangle on the pegs" 0

# --- brain: voice, perception, GUI, demo ----------------------------------------

# download the demo policies from Hugging Face into models/ (the paths skills.yaml points at)
fetch-models:
    #!/usr/bin/env bash
    set -euo pipefail
    for m in act-pick-reindeer act-pick-snowman act-pick-santa act-cube-act1 act-cube-act2 act-cube-push act-pegs-cube; do
        uv run hf download "beltra2002/phy-ed-v1-$m" --local-dir "models/$m"
    done


# unit tests (mocks only, no hardware or network)
test:
    uv run pytest -q

# check that the arm ports in .env exist and each arm id has a calibration file
arms:
    uv run python scripts/check_hardware.py

# create or update the ElevenLabs agent from skills.yaml, the tool specs and brain/agent_prompt.md
agent:
    uv run python scripts/create_agent.py

# GUI only, fake camera and a looping mock plan (no keys, no Mosaico)
gui-demo:
    uv run python -m brain.dashboard --demo

# text console, everything real except the arm: Claude perception, replayed demo scene, local Mosaico, GUI
console-mock:
    uv run python -m brain.console --runner mock --perception claude-api --frames scene --mosaico local

# voice session, everything real except the arm (same backends as console-mock)
voice-mock:
    uv run python -m brain.voice --runner mock --perception claude-api --frames scene --mosaico local

# voice on the real arm: live top camera, lerobot-rollout per skill (rollouts stay local, never in Mosaico)
voice-robot:
    HF_HUB_OFFLINE=1 HF_HUB_CACHE="${HF_HUB_CACHE:-$HOME/.cache/huggingface/hub_local}" uv run python -m brain.voice --runner rollout --perception claude-api --frames camera --mosaico local

# print the lerobot-rollout command for each skill without moving the arm
robot-dry-run:
    uv run python -m brain.console --runner rollout --dry-run --perception mock --frames camera --dashboard-port 0

# perception accuracy and latency on demo frames
eval-perception *models="claude-haiku-5-5 claude-opus-5-5":
    uv run python scripts/eval_perception.py --backend api --model {{models}}

# rebuild the demo start-position map from Mosaico (after ingesting new demos)
coverage skill="pick_place_reindeer":
    uv run python scripts/build_coverage.py {{skill}}

# THE DEMO: checks, Mosaico, GUI opened in the browser, voice session. mode = robot | mock
demo mode="robot" *args:
    bash scripts/demo.sh {{mode}} {{args}}

# check the organisers' Mosaico through the cloud-box tunnel (read-only): sequence count and ours
mosaico-event:
    #!/usr/bin/env bash
    set -euo pipefail
    ss -ltn | grep -q ":16726 " || ssh -o BatchMode=yes -o ExitOnForwardFailure=yes -fN -L "16726:${MOSAICO_TUNNEL_TARGET}" "${MOSAICO_TUNNEL}"
    MOSAICO_HOST=localhost MOSAICO_PORT=16726 uv run python -c "from brain.mosaico_q import MosaicoQueries; r = MosaicoQueries().run('overview', None); print(r.get('summary') or r)"

# ingest the cube demos into the Mosaico in .env (`just ingest-cubes local` for the rehearsal stack):
# claudeo_bisio_cube_tower as stack_tower demos; with push_dir, also a COMPLETE copy of
# claudeo_bisio_cube_tower_push as push_tower demos (skills.yaml picks its odd episodes). The
# laptop copy lacks its even episodes, so it is never used. Each dataset is validated first.
ingest-cubes target="env" push_dir="":
    #!/usr/bin/env bash
    set -euo pipefail
    if [ "{{target}}" = local ]; then host=localhost; port=6726; else host="${MOSAICO_HOST:-localhost}"; port="${MOSAICO_PORT:-6726}"; fi
    if [ "$port" = 16726 ]; then
        ss -ltn | grep -q ":16726 " || ssh -o BatchMode=yes -o ExitOnForwardFailure=yes -fN -L "16726:${MOSAICO_TUNNEL_TARGET}" "${MOSAICO_TUNNEL}"
    fi
    export MOSAICO_DAEMON_URL="$host:$port" MOSAICO_HOST="$host" MOSAICO_PORT="$port"
    echo "ingesting claudeo_bisio_cube_tower (stack_tower) into $host:$port"
    just ingest data/claudeo_bisio_cube_tower claudeo_bisio_cube_tower '{"skill": "stack_tower", "task": "cube_tower"}'
    if [ -n "{{push_dir}}" ]; then
        echo "ingesting {{push_dir}} (push_tower) into $host:$port"
        just ingest "{{push_dir}}" claudeo_bisio_cube_tower_push '{"skill": "push_tower", "task": "cube_tower"}'
    fi
