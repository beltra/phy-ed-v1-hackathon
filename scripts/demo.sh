#!/usr/bin/env bash
# One command for the demo: checks, Mosaico, GUI in the browser, voice session.
#   scripts/demo.sh robot   real arm, live top camera; rollouts stay local (eval runs never go to Mosaico)
#   scripts/demo.sh mock    everything real except the arm (replayed reindeer demo)
# Extra arguments are passed to `python -m brain.voice` (e.g. --input-device 4).
set -euo pipefail

MODE="${1:-robot}"
shift || true
cd "$(dirname "$0")/.."
PORT=8765
URL="http://127.0.0.1:${PORT}/"

die() { echo "demo: $*" >&2; exit 1; }

[ -f .env ] || die ".env missing"
# Arm ports, ids and cameras come from ~/mosaico/.env, where the arms are found and calibrated.
if [ "$MODE" = "robot" ]; then
    uv run python scripts/sync_hardware_env.py || die "fix the hardware above (see \`just arms\`)"
else
    uv run python scripts/sync_hardware_env.py >/dev/null || true
fi
set -a; . ./.env; set +a
# SmolVLA rollouts load their language backbone from the Hugging Face cache; the default
# ~/.cache/huggingface/hub is a symlink to an unmounted drive here, so point at the local copy and
# never download. Exported so the lerobot-rollout child processes inherit it.
export HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-1}"
export HF_HUB_CACHE="${HF_HUB_CACHE:-$HOME/.cache/huggingface/hub_local}"
# USB resets renumber the cameras (/dev/videoN). Resolve each one from its fixed by-id name at
# every start, so a renumbered camera is still found; .env values are used if the name is absent.
resolve_cam() {  # $1 = by-id name prefix, $2 = variable to set
    local link="/dev/v4l/by-id/$1-video-index0"
    if [ -e "$link" ]; then
        local dev; dev=$(readlink -f "$link")
        printf -v "$2" '%s' "${dev#/dev/video}"
        export "${2?}"
        echo "demo: $2=${!2} ($1)"
    fi
}
resolve_cam "${TOP_CAM_ID:-usb-Logi_C270_HD_WebCam_Logi_C270_HD_WebCam_Logi_C270_HD_WebCam}" TOP_CAM
resolve_cam "${WRIST_CAM_ID:-usb-Innomaker_Innomaker-U20CAM-1080p-S1_SN0001}" WRIST_CAM
for k in ANTHROPIC_API_KEY ELEVENLABS_API_KEY ELEVENLABS_AGENT_ID; do
    [ -n "${!k:-}" ] || die "$k is empty in .env"
done

case "$MODE" in
    robot)
        BACKENDS=(--runner rollout --perception claude-api --frames camera --mosaico local --no-durations-from-mosaico)
        [ -e "/dev/video${TOP_CAM:-x}" ] || die "top camera /dev/video${TOP_CAM:-?} not found"
        ;;
    mock)
        BACKENDS=(--runner mock --perception claude-api --frames scene --mosaico local)
        ;;
    *) die "usage: scripts/demo.sh robot|mock [voice args]" ;;
esac

if ss -ltn 2>/dev/null | grep -q ":${PORT} "; then
    die "port ${PORT} is busy (another brain or dashboard running?)"
fi

# The organisers' Mosaico is only reachable from the cloud box: with MOSAICO_TUNNEL=<ssh host> and
# MOSAICO_TUNNEL_TARGET=<ip:port>, forward MOSAICO_PORT on this laptop to it.
if [ -n "${MOSAICO_TUNNEL:-}" ]; then
    if ! ss -ltn 2>/dev/null | grep -q ":${MOSAICO_PORT} "; then
        echo "demo: opening the Mosaico tunnel through ${MOSAICO_TUNNEL}"
        ssh -o BatchMode=yes -o ConnectTimeout=10 -o ExitOnForwardFailure=yes -fN \
            -L "${MOSAICO_PORT}:${MOSAICO_TUNNEL_TARGET:?set MOSAICO_TUNNEL_TARGET}" "$MOSAICO_TUNNEL" \
            || die "Mosaico tunnel through ${MOSAICO_TUNNEL} failed"
    fi
# The local stack only matters when Mosaico points at this laptop.
elif [ "${MOSAICO_HOST:-localhost}" = "localhost" ] || [ "${MOSAICO_HOST:-}" = "127.0.0.1" ]; then
    if ! ss -ltn 2>/dev/null | grep -q ":${MOSAICO_PORT:-6726} "; then
        echo "demo: starting the local Mosaico stack"
        (cd ~/mosaico && just mosaico-up) >/dev/null
    fi
fi

# Open the GUI once the dashboard answers; an app window has no tabs or address bar.
(
    # Startup can take over a minute (Mosaico duration queries through the tunnel, camera, warm start).
    for _ in $(seq 1 360); do
        if curl -fs -o /dev/null "${URL}status"; then
            if command -v google-chrome >/dev/null; then
                google-chrome --app="$URL" --new-window >/dev/null 2>&1 &
            else
                xdg-open "$URL" >/dev/null 2>&1 &
            fi
            exit 0
        fi
        sleep 0.5
    done
    echo "demo: dashboard did not come up on ${URL}" >&2
) &

echo "demo: mode=${MODE}. Press Talk in the GUI (or Enter here) to speak; s+Enter stops the arm, q+Enter quits."
exec uv run python -m brain.voice "${BACKENDS[@]}" --dashboard-port "$PORT" "$@"
