#!/usr/bin/env bash
# Soak test (plan M3.5): a doli-server with the real engines on its own
# database and port, the mixed load of soak.mjs for HOURS, then the leak
# analysis. The server is stopped at the end; the database is kept for a look.
#
#   web/soak/run.sh OUT_DIR [HOURS]      default 8 hours
#   DOLI_SOAK_MODEL=qwen4-35b-a3b web/soak/run.sh OUT_DIR    the model to serve
#                                        (default: the configuration's, Inkling)
#
# Needs both GPUs free (Inkling about 10 GB each; Qwen4 all of both, with the
# embedder's share of the Titan V), the models, and a built tree
# (build/release) plus web/dist.
set -euo pipefail

OUT="${1:?usage: run.sh OUT_DIR [HOURS]}"
HOURS="${2:-8}"
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
PORT="${DOLI_SOAK_PORT:-18430}"
DB="${DOLI_SOAK_DB:-doli_soak}"
mkdir -p "$OUT"
OUT="$(cd "$OUT" && pwd)"

dropdb --if-exists --force "$DB"
createdb "$DB"
MODEL_ARGS=()
[ -n "${DOLI_SOAK_MODEL:-}" ] && MODEL_ARGS=(--model "$DOLI_SOAK_MODEL")
"$ROOT/build/release/bin/doli-server" "${MODEL_ARGS[@]}" --port "$PORT" --db "dbname=$DB" \
  --runs-dir "$OUT/runs" --log-dir "$OUT/engine-logs" --socket-dir "$OUT" >"$OUT/server.log" 2>&1 &
SERVER=$!
trap 'kill $SERVER 2>/dev/null; wait $SERVER 2>/dev/null || true' EXIT
for _ in $(seq 600); do
  curl -sf "http://127.0.0.1:$PORT/api/health" | grep -q '"status": *"ok"' && break
  kill -0 $SERVER 2>/dev/null || { echo "doli-server exited; see $OUT/server.log" >&2; exit 1; }
  sleep 1
done

cd "$ROOT/web"
status=0
node soak/soak.mjs --base "http://127.0.0.1:$PORT" --hours "$HOURS" --out "$OUT" --db "$DB" --server-pid "$SERVER" || status=$?
node soak/soak.mjs --analyze "$OUT" | tee "$OUT/analysis.txt"
exit $status
