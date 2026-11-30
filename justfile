# claudeo_bisio brain: `just` lists recipes. Keys and addresses come from .env.
set dotenv-load

default:
    @just --list

# unit tests (mocks only, no hardware or network)
test:
    uv run pytest -q

# copy arm ports/ids and cameras from ~/mosaico/.env, then check ports and calibration files
arms:
    uv run python scripts/sync_hardware_env.py

# local Mosaico stack (lives in ~/mosaico)
mosaico-up:
    cd ~/mosaico && just mosaico-up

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
    ss -ltn | grep -q ":16726 " || ssh -o BatchMode=yes -o ExitOnForwardFailure=yes -fN -L 16726:172.31.37.219:6726 hackathon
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
    cd ~/mosaico
    echo "ingesting claudeo_bisio_cube_tower (stack_tower) into $host:$port"
    just ingest data/claudeo_bisio_cube_tower claudeo_bisio_cube_tower '{"skill": "stack_tower", "task": "cube_tower"}'
    if [ -n "{{push_dir}}" ]; then
        echo "ingesting {{push_dir}} (push_tower) into $host:$port"
        just ingest "{{push_dir}}" claudeo_bisio_cube_tower_push '{"skill": "push_tower", "task": "cube_tower"}'
    fi
