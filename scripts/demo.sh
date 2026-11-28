#!/usr/bin/env bash
# One command for the demo: checks, Mosaico, GUI in the browser, voice session.
#   scripts/demo.sh robot   real arm, live top camera, rollouts ingested to Mosaico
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
for k in ANTHROPIC_API_KEY ELEVENLABS_API_KEY ELEVENLABS_AGENT_ID; do
    [ -n "${!k:-}" ] || die "$k is empty in .env"
done

case "$MODE" in
    robot)
        BACKENDS=(--runner rollout --perception claude-api --frames camera --mosaico local --ingest-rollouts)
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
    for _ in $(seq 1 120); do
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
