#!/usr/bin/env bash
# Living Mind — 1-command plug-and-play launcher for Apple Silicon Macs
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT_DIR"

MODE="studio"
PORT="8787"
NO_OPEN="0"
for arg in "$@"; do
  case "$arg" in
    --gateway) MODE="gateway"; PORT="8791" ;;
    --no-open) NO_OPEN="1" ;;
    --port=*)  PORT="${arg#*=}" ;;
    -h|--help)
      echo "Usage: ./start.sh [--gateway] [--port=PORT] [--no-open]"
      echo "  (default)   Launch the Living Mind Book Studio web UI on http://127.0.0.1:8787"
      echo "  --gateway   Launch the OpenAI-compatible multi-LoRA MLX API on http://127.0.0.1:8791/v1"
      exit 0
      ;;
  esac
done

# 1. Auto-create .venv if missing
if [ ! -x ".venv/bin/python" ]; then
  echo "[Living Mind] Setting up Python virtual environment (.venv)..."
  if command -v uv >/dev/null 2>&1; then
    uv venv --python 3.12 .venv
    uv pip install --python .venv/bin/python -e ".[embeddings]"
  else
    python3 -m venv .venv
    .venv/bin/pip install --upgrade pip
    .venv/bin/pip install -e ".[embeddings]"
  fi
fi

# 2. Auto-create .env from .env.example if missing
if [ ! -f ".env" ] && [ -f ".env.example" ]; then
  cp .env.example .env
  echo "[Living Mind] Created .env from .env.example (edit .env anytime to switch MLX models)."
fi

export PYTHONPATH="$ROOT_DIR"

if [ "$MODE" = "gateway" ]; then
  echo "[Living Mind] Starting OpenAI-compatible Multi-LoRA Gateway on http://127.0.0.1:${PORT}/v1 ..."
  exec .venv/bin/python tools/run_living_mind_gateway.py
else
  URL="http://127.0.0.1:${PORT}"
  echo "[Living Mind] Starting Book Studio UI on ${URL} ..."
  if [ "$NO_OPEN" = "0" ] && command -v open >/dev/null 2>&1; then
    (sleep 2 && open "$URL") >/dev/null 2>&1 &
  fi
  exec .venv/bin/python -m uvicorn living_mind.server:app --host 127.0.0.1 --port "$PORT"
fi
