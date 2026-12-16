#!/usr/bin/env bash
# Builds and starts Doli.cpp (engines, server and web app) with one command,
# then prints the URL to open.
#
#   ./doli.sh [up]        build what changed, start the server, wait until ready
#   ./doli.sh down        stop it (the server stops both engines and frees the GPUs)
#   ./doli.sh restart     down, then up
#   ./doli.sh status      is it running, and are the database and engines ready
#   ./doli.sh logs        follow the server log
#
# Options for up and restart:
#   --service       install to /opt/doli and run as the systemd service
#                   doli-server@$USER (asks for sudo). Without it, the server
#                   runs from the build tree as a background process.
#   --port N        listen on another port (build-tree mode; default 8420)
#   --no-build      start what is already built
#   --test          run the unit tests after the build
#
# One-time machine setup (NVIDIA driver, CUDA 12.8, packages, Node.js 22,
# PostgreSQL role, models) is in deploy/install.md, steps 1-4, 9 and 10. This
# script checks for each and says which step is missing. It builds Drogon
# (step 6) and creates the database itself when they are missing.
#
# Build-tree mode keeps its files in ~/.local/state/doli: server.pid,
# server.log, and the run records in runs/.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
STATE="${XDG_STATE_HOME:-$HOME/.local/state}/doli"
PID_FILE="$STATE/server.pid"
LOG_FILE="$STATE/server.log"
BIN="$ROOT/build/release/bin"
PREFIX=/opt/doli
UNIT="doli-server@$USER"
MODELS="${DOLI_MODEL_DIR:-$HOME/models}"
READY_TIMEOUT_S=420   # the LLM engine loads in about a minute; allow for a busy machine

cmd=up; service=0; build=1; tests=0; port=""
if [[ $# -gt 0 && $1 != -* ]]; then cmd=$1; shift; fi
while [[ $# -gt 0 ]]; do
  case $1 in
    --service) service=1 ;;
    --port) port=${2:?--port needs a number}; shift ;;
    --no-build) build=0 ;;
    --test) tests=1 ;;
    -h|--help) sed -n '2,25p' "$0" | sed 's/^# \{0,1\}//'; exit 0 ;;
    *) echo "unknown option: $1 (see ./doli.sh --help)" >&2; exit 2 ;;
  esac
  shift
done

if [[ -t 1 ]]; then B=$'\e[1m'; G=$'\e[32m'; Y=$'\e[33m'; R=$'\e[31m'; N=$'\e[0m'; else B= G= Y= R= N=; fi
step() { echo "${B}==> $*${N}"; }
warn() { echo "${Y}warning:${N} $*" >&2; }
die()  { echo "${R}error:${N} $*" >&2; exit 1; }

# --- Helpers -------------------------------------------------------------------------

# The pid of the build-tree server, if it is running.
running_pid() {
  [[ -f $PID_FILE ]] || return 1
  local pid; pid=$(<"$PID_FILE")
  [[ -n $pid && -r /proc/$pid/cmdline ]] || return 1
  tr '\0' ' ' <"/proc/$pid/cmdline" | grep -q "doli-server" || return 1
  echo "$pid"
}

service_active() { systemctl is-active --quiet "$UNIT" 2>/dev/null; }

# host and port the server will listen on, from its own effective configuration.
listen_addr() {
  local -a args=()
  if [[ $1 == service ]]; then
    args=("$PREFIX/bin/doli-server" --config /etc/doli/server.json)
  else
    args=("$BIN/doli-server")
    [[ -n $port ]] && args+=(--port "$port")
  fi
  "${args[@]}" --print-config | python3 -c 'import json,sys; c=json.load(sys.stdin); print(c["host"], c["port"])'
}

# One line on /api/health, or nothing if the server does not answer.
health_line() {
  curl -sf --max-time 3 "http://$1/api/health" 2>/dev/null | python3 -c '
import json, sys
h = json.load(sys.stdin)
e = h.get("engines", {})
parts = [r + " " + e[r]["state"] for r in ("llm", "aux") if r in e]
db = "ok" if h["database"]["ok"] else "down"
print(h["status"], f"database {db},", ", ".join(parts))' 2>/dev/null || true
}

wait_ready() {  # addr, pid (0 for the service)
  local addr=$1 pid=$2 line="" last="" t0=$SECONDS
  step "Waiting for the database and both engines (the LLM engine takes about a minute)"
  while (( SECONDS - t0 < READY_TIMEOUT_S )); do
    if [[ $pid != 0 ]] && ! kill -0 "$pid" 2>/dev/null; then
      echo; tail -n 30 "$LOG_FILE" >&2
      die "doli-server exited during start-up; the log is above and in $LOG_FILE"
    fi
    if [[ $pid == 0 ]] && ! service_active; then
      journalctl -u "$UNIT" -n 30 --no-pager >&2 || true
      die "the service stopped during start-up (journalctl -u $UNIT)"
    fi
    line=$(health_line "$addr")
    [[ $line == ok* ]] && { echo "    $line"; return 0; }
    if [[ -n $line && $line != "$last" ]]; then echo "    $line"; last=$line; fi
    if [[ $line == *failed* ]]; then
      warn "an engine failed to start. Usual causes: a missing model file, or another process holding GPU memory"
      break
    fi
    sleep 2
  done
  [[ -n $line ]] || die "no answer from http://$addr/api/health after ${READY_TIMEOUT_S}s"
  warn "not fully ready (${line}). The app still opens; the System screen shows the engines and has Restart"
  return 0
}

print_url() {
  local host=${1% *} p=${1#* }
  echo
  echo "${G}${B}Doli.cpp is running:  http://$host:$p${N}"
  if [[ $host == 127.0.0.1 || $host == localhost ]]; then
    echo "From another machine:  ssh -L $p:127.0.0.1:$p $(hostname)   then open http://127.0.0.1:$p"
  fi
  if (( service )); then
    echo "Stop: ./doli.sh down --service    Log: journalctl -u $UNIT -f"
  else
    echo "Stop: ./doli.sh down    Log: ./doli.sh logs ($LOG_FILE)"
  fi
}

# --- Checks ------------------------------------------------------------------------------

check_machine() {
  step "Checking the machine"
  local missing=0
  need() {  # command, what, install.md step
    command -v "$1" >/dev/null 2>&1 || { echo "  ${R}missing${N} $2 (deploy/install.md step $3)"; missing=1; }
  }
  need nvidia-smi "NVIDIA driver 580" 1
  need cmake "cmake" 2; need ninja "ninja-build" 2; need g++-13 "g++-13" 2
  need psql "postgresql-16" 2; need curl "curl" 2; need python3 "python3" 2
  [[ -x /usr/local/cuda-12.8/bin/nvcc ]] || { echo "  ${R}missing${N} CUDA 12.8 in /usr/local/cuda-12.8 (step 3)"; missing=1; }
  if command -v node >/dev/null; then
    local major; major=$(node -p 'process.versions.node.split(".")[0]')
    (( major >= 20 )) || { echo "  ${R}too old${N} Node.js $(node --version), need 22 (step 4)"; missing=1; }
  else
    echo "  ${R}missing${N} Node.js 22 (step 4)"; missing=1
  fi
  local f
  for f in inkling-2-mini/Inkling-2-Mini-UD-Q4_K_M.gguf inkling-2-mini/dspark-Inkling-2-Mini-Q8_0.gguf \
           inkling-2-mini/mmproj-F16.gguf qwen3/Qwen3-Embedding-0.6B-Q8_0.gguf qwen3/qwen3-reranker-0.6b-q8_0.gguf; do
    [[ -f $MODELS/$f ]] || { echo "  ${R}missing${N} model $MODELS/$f (step 10)"; missing=1; }
  done
  (( missing == 0 )) || die "set up what is missing above, then run ./doli.sh again"

  # The GPUs may be shared with other work: say so early rather than fail at load.
  local free
  free=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits 2>/dev/null | sort -n | head -1)
  if [[ -n $free ]] && (( free < 10500 )); then
    warn "a GPU has only ${free} MiB free; the engines need about 10.5 GB on each card. See nvidia-smi"
  fi
  echo "  ok: driver, CUDA 12.8, toolchain, Node.js $(node --version), PostgreSQL client, models in $MODELS"
}

check_database() {
  step "Checking the database"
  pg_isready -q 2>/dev/null || die "PostgreSQL is not running: sudo systemctl start postgresql (deploy/install.md step 9)"
  if ! psql -d postgres -Atqc 'select 1' >/dev/null 2>&1; then
    die "PostgreSQL has no role for $USER. Run, once:
    sudo -u postgres createuser --createdb --createrole \"$USER\"
    sudo -u postgres psql -d template1 -c 'CREATE EXTENSION IF NOT EXISTS vector'"
  fi
  if ! psql -d doli -Atqc 'select 1' >/dev/null 2>&1; then
    echo "  creating database \"doli\""
    createdb doli
  fi
  if [[ $(psql -d doli -Atqc "select 1 from pg_extension where extname = 'vector'") != 1 ]]; then
    psql -d doli -qc 'CREATE EXTENSION IF NOT EXISTS vector' >/dev/null 2>&1 || die "pgvector is not enabled in \"doli\". Run, once:
    sudo -u postgres psql -d doli -c 'CREATE EXTENSION IF NOT EXISTS vector'
  (deploy/postgres.md explains it; pgvector 0.8+ is recommended)"
  fi
  echo "  ok: database \"doli\" with pgvector"
}

# --- Build ---------------------------------------------------------------------------------

build_all() {
  step "Building the web app"
  (
    cd "$ROOT/web"
    if [[ ! -d node_modules || package-lock.json -nt node_modules/.package-lock.json ]]; then
      npm ci --no-audit --no-fund
    fi
    npm run build --silent
  )

  if ! compgen -G "$HOME/.local/opt/doli-deps/lib*/cmake/Drogon/DrogonConfig.cmake" >/dev/null; then
    step "Building Drogon 1.9 into ~/.local/opt/doli-deps (once, a few minutes)"
    "$ROOT/deploy/build-drogon.sh"
  fi

  step "Building the engine and the server (release)"
  cd "$ROOT"
  [[ -f build/release/CMakeCache.txt ]] || cmake --preset release
  cmake --build --preset release
  if (( tests )); then
    step "Running the unit tests"
    ctest --preset unit --output-on-failure
  fi
}

# --- Up / down -------------------------------------------------------------------------------

up_local() {
  local pid addr
  if pid=$(running_pid); then
    addr=$(listen_addr local)
    echo "doli-server is already running (pid $pid). Use ./doli.sh restart to start the new build."
    wait_ready "${addr% *}:${addr#* }" "$pid"; print_url "$addr"; return
  fi
  service_active && die "the service $UNIT is running; stop it first (./doli.sh down --service)"
  [[ -x $BIN/doli-server ]] || die "no build in build/release; run without --no-build"
  [[ -f $ROOT/web/dist/index.html ]] || die "no web build in web/dist; run without --no-build"

  addr=$(listen_addr local)
  if curl -s --max-time 2 -o /dev/null "http://${addr% *}:${addr#* }/"; then
    die "something else already answers on ${addr% *}:${addr#* }; stop it or use --port"
  fi

  step "Migrating the database"
  "$BIN/doli-server" --migrate-only ${port:+--port "$port"} >>"$LOG_FILE" 2>&1 ||
    { tail -n 20 "$LOG_FILE" >&2; die "migration failed; see $LOG_FILE"; }

  step "Starting doli-server (log: $LOG_FILE)"
  mkdir -p "$STATE"
  echo "--- $(date -Is) ./doli.sh up" >>"$LOG_FILE"
  # setsid: the server outlives this shell and the terminal.
  setsid "$BIN/doli-server" ${port:+--port "$port"} </dev/null >>"$LOG_FILE" 2>&1 &
  pid=$!
  echo "$pid" >"$PID_FILE"
  echo "    pid $pid"
  wait_ready "${addr% *}:${addr#* }" "$pid"
  print_url "$addr"
}

down_local() {
  local pid
  if ! pid=$(running_pid); then
    rm -f "$PID_FILE"
    echo "doli-server (build tree) is not running."
    return
  fi
  step "Stopping doli-server (pid $pid) and its engines"
  kill -TERM "$pid"
  for _ in $(seq 60); do kill -0 "$pid" 2>/dev/null || break; sleep 0.5; done
  if kill -0 "$pid" 2>/dev/null; then
    warn "still running after 30 s; sending SIGKILL"
    kill -KILL "$pid" 2>/dev/null || true
  fi
  rm -f "$PID_FILE"
  echo "    stopped"
}

up_service() {
  running_pid >/dev/null && die "a build-tree server is running; stop it first (./doli.sh down)"
  [[ -z $port ]] || warn "--port is ignored with --service; set \"port\" in /etc/doli/server.json"
  step "Installing to $PREFIX (sudo)"
  sudo cmake --install "$ROOT/build/release" --prefix "$PREFIX" >/dev/null
  if [[ ! -f /etc/doli/server.json ]]; then
    sudo mkdir -p /etc/doli
    sudo cp "$PREFIX/share/doli/deploy/doli-server.example.json" /etc/doli/server.json
    echo "    wrote /etc/doli/server.json (defaults)"
  fi
  sudo cp "$PREFIX/share/doli/deploy/doli-server@.service" /etc/systemd/system/
  sudo systemctl daemon-reload

  step "Migrating the database"
  "$PREFIX/bin/doli-server" --config /etc/doli/server.json --migrate-only >/dev/null

  step "Starting the service $UNIT"
  sudo systemctl enable --quiet "$UNIT"
  sudo systemctl restart "$UNIT"   # restart: the web app and binaries are read at start-up
  local addr; addr=$(listen_addr service)
  wait_ready "${addr% *}:${addr#* }" 0
  print_url "$addr"
}

down_service() {
  if service_active; then
    step "Stopping the service $UNIT"
    sudo systemctl stop "$UNIT"
    echo "    stopped (it still starts at boot; sudo systemctl disable $UNIT to stop that)"
  else
    echo "The service $UNIT is not running."
  fi
}

status() {
  local pid addr line
  if pid=$(running_pid); then
    addr=$(listen_addr local)
    echo "build tree: running, pid $pid, http://${addr% *}:${addr#* }"
  elif service_active; then
    addr=$(listen_addr service)
    echo "service $UNIT: active, http://${addr% *}:${addr#* }"
  else
    echo "not running"
    return 3
  fi
  line=$(health_line "${addr% *}:${addr#* }")
  echo "health: ${line:-no answer}"
}

# --- Main ------------------------------------------------------------------------------------

mkdir -p "$STATE"
case $cmd in
  up|restart)
    if [[ $cmd == restart ]]; then
      if (( service )); then down_service; else down_local; fi
    fi
    check_machine
    check_database
    (( build )) && build_all
    if (( service )); then up_service; else up_local; fi
    ;;
  down)
    if (( service )); then down_service
    elif running_pid >/dev/null; then down_local
    elif service_active; then down_service
    else down_local
    fi
    ;;
  status) status ;;
  logs)
    if service_active && ! running_pid >/dev/null; then journalctl -u "$UNIT" -f
    else tail -n 50 -F "$LOG_FILE"
    fi
    ;;
  *) echo "unknown command: $cmd (up, down, restart, status, logs; see --help)" >&2; exit 2 ;;
esac
