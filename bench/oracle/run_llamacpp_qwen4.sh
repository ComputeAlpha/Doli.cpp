#!/usr/bin/env bash
# Starts the Qwen4 reference llama.cpp server (build 13415, the prebuilt CUDA
# release; deploy/models.md) for oracle captures (qwen4 spec 14, Q1).
#
# Both cards, flash attention, FP16 K/V (the precision of the Q1 CPU
# reference), 64K context so the 44K-token passkey case fits. The first
# NCMOE layers' routed experts run on the CPU to leave room for the K/V and
# the long-prompt compute buffers; placement does not change the arithmetic
# beyond kernel rounding.
#
#   bench/oracle/run_llamacpp_qwen4.sh [extra llama-server args...]
#   ORACLE_NGL=0 bench/oracle/run_llamacpp_qwen4.sh     # CPU-only capture
#
# Environment:
#   LLAMA_CPP_QWEN4_DIR  extracted b13415 release (default ~/llama.cpp-qwen4-bin)
#   DOLI_MODEL_DIR       model directory           (default ~/models)
#   ORACLE_PORT          port                      (default 8098)
#   ORACLE_CTX           context length            (default 65536)
#   ORACLE_NCMOE         CPU expert layers         (default 3)
#   ORACLE_NGL           GPU layers                (default 99)
set -euo pipefail

LLAMA_CPP_QWEN4_DIR="${LLAMA_CPP_QWEN4_DIR:-$HOME/llama.cpp-qwen4-bin}"
DOLI_MODEL_DIR="${DOLI_MODEL_DIR:-$HOME/models}"
ORACLE_PORT="${ORACLE_PORT:-8098}"
ORACLE_CTX="${ORACLE_CTX:-65536}"
ORACLE_NCMOE="${ORACLE_NCMOE:-3}"
ORACLE_NGL="${ORACLE_NGL:-99}"
EXPECTED_BUILD="13415"

server="$LLAMA_CPP_QWEN4_DIR/llama-server"
model="$DOLI_MODEL_DIR/qwen4/Qwen4-35B-A3B-Q4_K_M.gguf"

[[ -x "$server" ]] || { echo "llama-server not found at $server" >&2; exit 1; }
[[ -f "$model" ]]  || { echo "model not found at $model" >&2; exit 1; }

if ! "$server" --version 2>&1 | grep -q "build $EXPECTED_BUILD"; then
  echo "warning: the Qwen4 oracle is pinned to llama.cpp build $EXPECTED_BUILD; found:" >&2
  "$server" --version 2>&1 | grep version >&2 || true
fi

# The Titan V runs the release's compute_70 PTX through the driver's JIT;
# a large cache keeps the compiled kernels across starts.
export CUDA_CACHE_MAXSIZE="${CUDA_CACHE_MAXSIZE:-4294967296}"
export CUDA_DEVICE_ORDER=PCI_BUS_ID

placement=(-ngl "$ORACLE_NGL")
if [[ "$ORACLE_NGL" != 0 ]]; then
  placement+=(-ncmoe "$ORACLE_NCMOE" -fit off)
else
  placement+=(-dev none)
fi

exec "$server" \
  -m "$model" \
  -c "$ORACLE_CTX" -fa on -ctk f16 -ctv f16 "${placement[@]}" \
  --host 127.0.0.1 --port "$ORACLE_PORT" \
  -np 1 --no-webui --jinja \
  "$@"
