#!/usr/bin/env bash
# One-step setup for MiniSkydive on Linux (Ubuntu / Debian / Fedora / Arch).
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
cd "$ROOT"

if [ -f "$ROOT/runtime/bootstrap.sh" ]; then
  exec bash "$ROOT/runtime/bootstrap.sh"
fi

echo "==> Setting up MiniSkydive Linux virtual environment..."
PYTHON_BIN=""
for cand in python3.12 python3.11 python3; do
  if command -v "$cand" >/dev/null 2>&1; then
    if "$cand" -c 'import sys; raise SystemExit(0 if sys.version_info >= (3, 11) else 1)' 2>/dev/null; then
      PYTHON_BIN="$cand"
      break
    fi
  fi
done

if [ -n "$PYTHON_BIN" ] && "$PYTHON_BIN" -m venv --help >/dev/null 2>&1; then
  "$PYTHON_BIN" -m venv "$ROOT/.venv"
  "$ROOT/.venv/bin/python" -m pip install --upgrade pip
  "$ROOT/.venv/bin/python" -m pip install -e "$ROOT" mss
  # Install Silero VAD ONNX weights WITHOUT pulling 2GB PyTorch
  "$ROOT/.venv/bin/python" -m pip install --no-deps silero-vad
else
  if ! command -v uv >/dev/null 2>&1; then
    curl -LsSf https://astral.sh/uv/install.sh | sh
    export PATH="$HOME/.local/bin:$PATH"
  fi
  uv venv --python 3.12 "$ROOT/.venv"
  uv pip install --python "$ROOT/.venv/bin/python" -e "$ROOT" mss
  # Install Silero VAD ONNX weights WITHOUT pulling 2GB PyTorch
  uv pip install --python "$ROOT/.venv/bin/python" --no-deps silero-vad
fi

if [ -x "$ROOT/.venv/bin/python" ]; then
  echo "[..] Verifying local Silero ONNX VAD..."
  "$ROOT/.venv/bin/python" -c "
from skydive_agent.audio.vad import make_vad
from skydive_agent.config import load_config
cfg = load_config('config.toml')
vad = make_vad(cfg.vad)
print('[OK] Local VAD backend ready:', vad.backend_name)
"
fi

date -Iseconds > "$ROOT/.venv/.miniskydive_linux_ready"
echo "[OK] MiniSkydive Linux environment ready."
