#!/usr/bin/env bash
# One-shot setup for macOS and Linux. Safe to re-run.
#   bash scripts/bootstrap.sh
set -euo pipefail
cd "$(dirname "$0")/.."

say() { printf '\033[1;34m==>\033[0m %s\n' "$*"; }
warn() { printf '\033[1;33m!!\033[0m %s\n' "$*"; }

OS=$(uname -s)
say "OS: $OS $(uname -m)"

# 1. uv (official installer, to ~/.local/bin)
if ! command -v uv >/dev/null; then
  say "installing uv"
  curl -LsSf https://astral.sh/uv/install.sh | sh
  export PATH="$HOME/.local/bin:$PATH"
fi
# pyproject needs uv >= 0.13 (mosaicolabs requires it)
UV_MINOR=$(uv --version | awk '{print $2}' | cut -d. -f2)
if [ "$(uv --version | awk '{print $2}' | cut -d. -f1)" = "0" ] && [ "$UV_MINOR" -lt 13 ]; then
  say "updating uv ($(uv --version))"
  uv self update || warn "uv self update failed (GitHub rate limit?). Try: uv self update --token \$(gh auth token)"
fi

# 2. just (via uv, no sudo/brew needed)
if ! command -v just >/dev/null; then
  say "installing just"
  uv tool install rust-just
fi

# 3. rsync / ssh / git
for c in git ssh rsync; do
  command -v "$c" >/dev/null || warn "$c missing: install it (macOS: xcode-select --install / brew install $c; Ubuntu: sudo apt install $c)"
done
if [ "$OS" = "Darwin" ] && rsync --version 2>/dev/null | grep -q "version 2\."; then
  warn "macOS ships an old rsync (2.x / openrsync); it works for -avhP, but 'brew install rsync' is nicer"
fi

# 4. Python env (Python 3.12, lerobot 0.7.0, Mosaico SDK, ElevenLabs)
say "creating Python env (first run downloads ~3-6 GB: torch + deps)"
uv python install 3.12
uv sync

# 5. Linux: serial-port access without chmod every time
if [ "$OS" = "Linux" ] && ! id -nG | grep -qw dialout; then
  warn "you are not in the 'dialout' group: run 'sudo usermod -aG dialout $USER' and log out/in,"
  warn "or use 'just ports-permission' each time you plug the arms."
fi

# 6. Linux: PortAudio runtime for the voice agent (sounddevice); macOS wheels bundle it
if [ "$OS" = "Linux" ] && ! ldconfig -p | grep -q libportaudio; then
  warn "PortAudio missing (voice mic/speaker): run 'sudo apt install libportaudio2'"
fi

# 7. .env
[ -f .env ] || { cp .env.example .env; say "created .env from .env.example: fill in ports/cameras/keys"; }

say "done. Now run: just doctor"
