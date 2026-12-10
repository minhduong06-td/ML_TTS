#!/usr/bin/env bash
set -euo pipefail

# Resolve paths relative to this script, not the original author's machine.
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export AI_ROOT="${AI_ROOT:-$(cd "$SCRIPT_DIR/.." && pwd)}"
export VITS_PYTHON="${VITS_PYTHON:-$AI_ROOT/tts/bin/python}"
# The bundled torch is CPU only, so CUDA is off unless asked for.
export USE_CUDA="${USE_CUDA:-0}"

cd "$AI_ROOT/web/be"
python3 app.py
