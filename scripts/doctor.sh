#!/usr/bin/env bash
# Checks the machine is ready for the hackathon. Prints PASS/WARN/FAIL per item.
cd "$(dirname "$0")/.."
fail=0
pass() { printf '  \033[32mPASS\033[0m %s\n' "$*"; }
warn() { printf '  \033[33mWARN\033[0m %s\n' "$*"; }
bad()  { printf '  \033[31mFAIL\033[0m %s\n' "$*"; fail=1; }

echo "tools"
for c in git ssh rsync uv just; do
  if command -v "$c" >/dev/null; then v=$([ "$c" = ssh ] && ssh -V 2>&1 || $c --version 2>&1); pass "$c (${v%%$'\n'*})"; else bad "$c missing"; fi
done

echo "python env"
if uv run --frozen python - <<'EOF'
import importlib.util, sys
mods = ["lerobot", "mosaicolabs", "elevenlabs", "torch", "cv2", "serial", "sounddevice"]
missing = [m for m in mods if importlib.util.find_spec(m) is None]
print("   python", sys.version.split()[0])
if missing:
    print("   missing:", missing); sys.exit(1)
import torch
dev = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
name = torch.cuda.get_device_name(0) if dev == "cuda" else dev
print(f"   torch {torch.__version__}, device {name}")
x = torch.randn(256, 256, device=dev); (x @ x).sum().item()
from mosaicolabs.bridges.lerobot import LeRobotInjector  # the LeRobot bridge (SDK main only)
from lerobot.motors.feetech import FeetechMotorsBus  # SO-101 servos (lerobot 0.7 drives them over pyserial)
EOF
then pass "lerobot + mosaicolabs (LeRobot bridge) + elevenlabs + torch import and compute"; else bad "python env broken: run 'just setup'"; fi

for c in lerobot-record lerobot-train mosaico; do
  [ -x ".venv/bin/$c" ] && pass "$c" || bad "$c not in .venv/bin"
done

echo "config"
[ -f .env ] && pass ".env present" || warn ".env missing: cp .env.example .env"
if [ -f .env ]; then
  grep -q '^ELEVENLABS_API_KEY=.\+' .env && pass "ELEVENLABS_API_KEY set" || warn "ELEVENLABS_API_KEY empty (credits come at the event)"
fi
if grep -q "^Host hackathon" ~/.ssh/config 2>/dev/null; then pass "ssh alias 'hackathon'"; else warn "no 'Host hackathon' in ~/.ssh/config yet (key/IP given at the event, see README)"; fi

echo "hardware"
if [ "$(uname -s)" = "Linux" ]; then
  id -nG | grep -qw dialout && pass "user in dialout group" || warn "not in dialout: 'sudo usermod -aG dialout \$USER' then re-login, or 'just ports-permission'"
  ls /dev/ttyACM* >/dev/null 2>&1 && pass "serial devices: $(ls /dev/ttyACM* | tr '\n' ' ')" || warn "no /dev/ttyACM* (arms not plugged)"
else
  ls /dev/tty.usbmodem* >/dev/null 2>&1 && pass "serial devices: $(ls /dev/tty.usbmodem* | tr '\n' ' ')" || warn "no /dev/tty.usbmodem* (arms not plugged)"
fi
if uv run --frozen python -c "import sounddevice as s; s.query_devices(kind='input'); s.query_devices(kind='output')" >/dev/null 2>&1; then
  pass "audio in/out (sounddevice)"
else
  warn "no audio via sounddevice: Linux 'sudo apt install libportaudio2'; check a mic/headset is connected"
fi
free_gb=$(df -Pk . | awk 'NR==2{print int($4/1048576)}')
[ "$free_gb" -ge 30 ] && pass "disk free ${free_gb} GB" || warn "disk free ${free_gb} GB: a 50-episode 2-camera image dataset is ~5 GB, keep >=30 GB"

echo
[ $fail = 0 ] && echo "doctor: ready" || { echo "doctor: fix the FAIL items"; exit 1; }
