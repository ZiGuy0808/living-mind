#!/usr/bin/env bash
# Living Mind — 1-command plug-and-play launcher for Apple Silicon Macs
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT_DIR"

MODE="studio"
PORT="8787"
NO_OPEN="0"
WARMUP="0"
for arg in "$@"; do
  case "$arg" in
    --all) MODE="all" ;;
    --status) MODE="status" ;;
    --stop) MODE="stop" ;;
    --gateway) MODE="gateway"; PORT="8791" ;;
    --no-open) NO_OPEN="1" ;;
    --warmup) WARMUP="1" ;;
    --port=*)  PORT="${arg#*=}" ;;
    -h|--help)
      cat <<'EOF'
Usage: ./start.sh [--gateway | --all | --status | --stop] [--port=PORT] [--no-open] [--warmup]
  (default)   Launch the Living Mind Book Studio web UI on http://127.0.0.1:8787
  --gateway   Launch the OpenAI-compatible multi-LoRA MLX API on http://127.0.0.1:8791/v1
  --all       Launch Book Studio (:8787, 0 GB GPU), DSH CPU Bridge (:8788, 0 GB GPU),
              and OpenAI MLX Gateway (:8791), with PID files in .pids/; wait for
              /api/health HTTP 200 on all 3 and print clean status URLs
  --status    Print live health & GPU status of :8787, :8788, :8791
  --stop      Cleanly stop tracked Living Mind processes (PID files in .pids/ only)
  --warmup    With --gateway/--all, pre-load the MLX model at startup (off by default)
  --port=PORT Override the Studio / Gateway port (default 8787; --gateway uses 8791)
  --no-open   Do not open a browser tab (Studio default)
EOF
      exit 0
      ;;
  esac
done

PID_DIR="$ROOT_DIR/.pids"

_health_code() {
  local port="$1"
  local code
  code="$(curl -sS --max-time 2 -o /dev/null -w '%{http_code}' "http://127.0.0.1:${port}/api/health" 2>/dev/null || true)"
  printf '%s' "${code:-000}"
}

_port_in_use() {
  lsof -nP -iTCP:"$1" -sTCP:LISTEN -t >/dev/null 2>&1
}

_pid_is_repo_service() {
  local pid="$1"
  local marker="$2"
  kill -0 "$pid" 2>/dev/null || return 1
  local cmd
  cmd="$(ps -p "$pid" -o command= 2>/dev/null || true)"
  case "$cmd" in
    *"$marker"*) ;;
    *) return 1 ;;
  esac
  local cwd
  cwd="$(lsof -a -p "$pid" -d cwd -Fn 2>/dev/null | sed -n 's/^n//p' | head -n 1 || true)"
  if [ -n "$cwd" ]; then
    case "$cwd" in
      "$ROOT_DIR"|"$ROOT_DIR"/*) ;;
      *) return 1 ;;
    esac
  fi
  return 0
}

_stop_services() {
  local stopped=0
  if [ ! -d "$PID_DIR" ]; then
    echo "[Living Mind] No tracked processes (.pids/ not found)."
    return 0
  fi
  local entry name marker pidfile pid waited
  for entry in "gateway:run_living_mind_gateway.py" "bridge:living_mind.dsh_bridge" "studio:living_mind.server:app"; do
    name="${entry%%:*}"
    marker="${entry#*:}"
    pidfile="$PID_DIR/${name}.pid"
    [ -f "$pidfile" ] || continue
    pid="$(tr -dc '0-9' < "$pidfile" || true)"
    if [ -z "$pid" ]; then
      echo "[Living Mind] ${name}: empty pid file; removing."
      rm -f "$pidfile"
      continue
    fi
    if ! kill -0 "$pid" 2>/dev/null; then
      echo "[Living Mind] ${name}: stale PID ${pid} (not running); removing pid file."
      rm -f "$pidfile"
      continue
    fi
    if ! _pid_is_repo_service "$pid" "$marker"; then
      echo "[Living Mind] ${name}: refusing to stop PID ${pid} (not a tracked Living Mind ${name} process)."
      continue
    fi
    echo "[Living Mind] Stopping ${name} (PID ${pid})..."
    kill -TERM "$pid" 2>/dev/null || true
    waited=0
    while kill -0 "$pid" 2>/dev/null && [ "$waited" -lt 100 ]; do
      sleep 0.1
      waited=$((waited + 1))
    done
    if kill -0 "$pid" 2>/dev/null; then
      echo "[Living Mind] ${name} did not exit after 10s; sending SIGKILL (PID ${pid})."
      kill -KILL "$pid" 2>/dev/null || true
      sleep 0.2
    fi
    rm -f "$pidfile"
    echo "[Living Mind] ${name}: stopped."
    stopped=$((stopped + 1))
  done
  if [ "$stopped" -eq 0 ]; then
    echo "[Living Mind] No running tracked processes found in .pids/."
  fi
}

_status_report() {
  local py="python3"
  if [ -x "$ROOT_DIR/.venv/bin/python" ]; then
    py="$ROOT_DIR/.venv/bin/python"
  fi
  "$py" - "$ROOT_DIR" <<'PY'
import json
import os
import re
import subprocess
import sys
import urllib.error
import urllib.request

root = sys.argv[1]
pid_dir = os.path.join(root, ".pids")
services = [
    ("Book Studio (:8787)", 8787, "studio.pid", "book_studio_server", "CPU-only (0 GB GPU)"),
    ("DSH Bridge  (:8788)", 8788, "bridge.pid", "cpu_bridge_zero_gpu", "CPU-only (0 GB GPU)"),
    ("MLX Gateway (:8791)", 8791, "gateway.pid", "mlx_live_cartridge_gateway", None),
]


def tracked_pid(pid_name):
    path = os.path.join(pid_dir, pid_name)
    if not os.path.isfile(path):
        return "pid=untracked"
    try:
        pid = int(open(path, encoding="utf-8").read().strip())
        os.kill(pid, 0)
        return f"pid={pid} (tracked)"
    except Exception:
        return "stale pid file"


for label, port, pid_name, expected_mode, static_gpu in services:
    code = 0
    body = None
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/api/health", timeout=2) as resp:
            code = resp.status
            body = json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        code = exc.code
    except Exception:
        code = 0
    pid_txt = tracked_pid(pid_name)
    if code == 200 and isinstance(body, dict) and body.get("ok"):
        mode = body.get("mode", "?")
        health = "HEALTHY" if mode == expected_mode else f"HEALTHY (mode={mode})"
    else:
        health = f"DOWN (HTTP {code or '000'})"
    if static_gpu:
        gpu_txt = static_gpu
    elif code == 200 and isinstance(body, dict):
        brain = body.get("brain") or {}
        loaded = bool(brain.get("loaded"))
        active = brain.get("active_mem_mb")
        peak = brain.get("peak_mem_mb")
        gpu_txt = (
            f"MLX loaded={loaded} active={active if active is not None else '?'} MB "
            f"peak={peak if peak is not None else '?'} MB"
        )
    else:
        gpu_txt = "GPU status unavailable (service down)"
    print(f"  {label:22s} {health:18s} {pid_txt:18s} {gpu_txt}")

stats = {}
try:
    out = subprocess.check_output(
        ["ioreg", "-r", "-c", "IOAccelerator", "-d", "1", "-w0"],
        text=True,
        stderr=subprocess.DEVNULL,
        timeout=3,
    )
    match = re.search(r'"PerformanceStatistics" = \{([^}]*)\}', out)
    if match:
        stats = {k: int(v) for k, v in re.findall(r'"([^"]+)"=(-?\d+)', match.group(1))}
except Exception:
    stats = {}
if stats:
    alloc_gb = stats.get("Alloc system memory", 0) / (1024 ** 3)
    in_use_gb = stats.get("In use system memory", 0) / (1024 ** 3)
    util = stats.get("Device Utilization %", 0)
    print(f"  System GPU: allocated={alloc_gb:.2f} GB, in_use={in_use_gb:.2f} GB, device_util={util}%")
PY
}

if [ "$MODE" = "status" ]; then
  echo "[Living Mind] Live service status:"
  _status_report
  exit 0
fi

if [ "$MODE" = "stop" ]; then
  _stop_services
  exit 0
fi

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

LAST_PID=""
LAST_REUSED="0"

_start_service() {
  local name="$1"
  local port="$2"
  local expected_mode="$3"
  shift 3
  local pidfile="$PID_DIR/${name}.pid"
  local logfile="$PID_DIR/${name}.log"
  local code mode
  LAST_PID=""
  LAST_REUSED="0"
  code="$(_health_code "$port")"
  if [ "$code" = "200" ]; then
    mode="$(curl -sS --max-time 2 "http://127.0.0.1:${port}/api/health" 2>/dev/null | sed -n 's/.*"mode"[[:space:]]*:[[:space:]]*"\([^"]*\)".*/\1/p' || true)"
    if [ "$mode" = "$expected_mode" ]; then
      echo "[Living Mind] ${name} already healthy on :${port} (mode=${mode}); reusing existing process."
      LAST_REUSED="1"
      return 0
    fi
    echo "[Living Mind] Port :${port} answered /api/health with mode='${mode}' (expected '${expected_mode}'). Refusing to duplicate." >&2
    return 2
  fi
  if _port_in_use "$port"; then
    echo "[Living Mind] Port :${port} is in use by an unrelated process (no healthy ${name} /api/health). Refusing to start duplicate." >&2
    return 2
  fi
  mkdir -p "$PID_DIR"
  echo "[Living Mind] Starting ${name} on 127.0.0.1:${port} ..."
  nohup "$@" </dev/null >"$logfile" 2>&1 &
  LAST_PID=$!
  printf '%s\n' "$LAST_PID" > "$pidfile"
  echo "[Living Mind] ${name} started (PID ${LAST_PID}); log: .pids/${name}.log"
  return 0
}

_wait_service() {
  local name="$1"
  local port="$2"
  local pid="$3"
  local logfile="$4"
  local timeout="$5"
  local start=$SECONDS
  while [ $((SECONDS - start)) -lt "$timeout" ]; do
    if [ -n "$pid" ] && ! kill -0 "$pid" 2>/dev/null; then
      echo "[Living Mind] ${name} exited before becoming healthy. Last log lines:" >&2
      tail -n 10 "$logfile" >&2 || true
      return 1
    fi
    if [ "$(_health_code "$port")" = "200" ]; then
      return 0
    fi
    sleep 0.5
  done
  echo "[Living Mind] Timed out after ${timeout}s waiting for ${name} on :${port}." >&2
  if [ -f "$logfile" ]; then
    tail -n 10 "$logfile" >&2 || true
  fi
  return 1
}

if [ "$MODE" = "gateway" ]; then
  echo "[Living Mind] Starting OpenAI-compatible Multi-LoRA Gateway on http://127.0.0.1:${PORT}/v1 ..."
  GATEWAY_ARGS=(--port "$PORT")
  if [ "$WARMUP" = "1" ]; then
    GATEWAY_ARGS+=(--warmup)
  fi
  exec .venv/bin/python tools/run_living_mind_gateway.py "${GATEWAY_ARGS[@]}"
elif [ "$MODE" = "all" ]; then
  START_FAILED="0"
  _start_service "studio" "8787" "book_studio_server" \
    .venv/bin/python -m uvicorn living_mind.server:app --host 127.0.0.1 --port 8787 || START_FAILED=1
  STUDIO_PID="$LAST_PID"
  STUDIO_REUSED="$LAST_REUSED"
  if [ "$START_FAILED" = "0" ]; then
    _start_service "bridge" "8788" "cpu_bridge_zero_gpu" \
      env LIVING_MIND_DSH_PORT=8788 .venv/bin/python -m living_mind.dsh_bridge || START_FAILED=1
    BRIDGE_PID="$LAST_PID"
    BRIDGE_REUSED="$LAST_REUSED"
  fi
  if [ "$START_FAILED" = "0" ]; then
    GATEWAY_CMD=(.venv/bin/python tools/run_living_mind_gateway.py --port 8791)
    if [ "$WARMUP" = "1" ]; then
      GATEWAY_CMD+=(--warmup)
    fi
    _start_service "gateway" "8791" "mlx_live_cartridge_gateway" "${GATEWAY_CMD[@]}" || START_FAILED=1
    GATEWAY_PID="$LAST_PID"
    GATEWAY_REUSED="$LAST_REUSED"
  fi
  if [ "$START_FAILED" != "0" ]; then
    echo "[Living Mind] Failed to launch all 3 services (see message above)." >&2
    exit 1
  fi

  WAIT_FAILED="0"
  if [ "$STUDIO_REUSED" != "1" ]; then
    _wait_service "studio" "8787" "$STUDIO_PID" ".pids/studio.log" "${STUDIO_STARTUP_TIMEOUT:-60}" || WAIT_FAILED=1
  fi
  if [ "$BRIDGE_REUSED" != "1" ]; then
    _wait_service "bridge" "8788" "$BRIDGE_PID" ".pids/bridge.log" "${BRIDGE_STARTUP_TIMEOUT:-60}" || WAIT_FAILED=1
  fi
  if [ "$GATEWAY_REUSED" != "1" ]; then
    DEFAULT_GATEWAY_TIMEOUT=90
    if [ "$WARMUP" = "1" ]; then
      DEFAULT_GATEWAY_TIMEOUT=300
    fi
    _wait_service "gateway" "8791" "$GATEWAY_PID" ".pids/gateway.log" "${GATEWAY_STARTUP_TIMEOUT:-$DEFAULT_GATEWAY_TIMEOUT}" || WAIT_FAILED=1
  fi
  if [ "$WAIT_FAILED" != "0" ]; then
    echo "[Living Mind] One or more services failed to become healthy. Check .pids/*.log and run ./start.sh --status." >&2
    exit 1
  fi

  echo
  echo "[Living Mind] All 3 services are healthy:"
  echo "  Book Studio UI (0 GB GPU):    http://127.0.0.1:8787"
  echo "  DSH CPU Bridge (0 GB GPU):    http://127.0.0.1:8788"
  echo "  OpenAI MLX Gateway (/v1):     http://127.0.0.1:8791/v1"
  echo "  Health endpoints:             http://127.0.0.1:8787/api/health | :8788/api/health | :8791/api/health"
  echo "  PID files & logs:             .pids/"
  echo "  Stop tracked services:        ./start.sh --stop"
  exit 0
else
  URL="http://127.0.0.1:${PORT}"
  echo "[Living Mind] Starting Book Studio UI on ${URL} ..."
  if [ "$NO_OPEN" = "0" ] && command -v open >/dev/null 2>&1; then
    (sleep 2 && open "$URL") >/dev/null 2>&1 &
  fi
  exec .venv/bin/python -m uvicorn living_mind.server:app --host 127.0.0.1 --port "$PORT"
fi
