#!/usr/bin/env bash
# Starts the reference llama.cpp server (build 12779) in the stock
# configuration from docs/doli_spec.md 5.10: loop core and all its slots on
# the Titan V, experts of layers 19-23 on the 3080 Ti, 64K context, 8-bit KV.
#
# This is the correctness oracle for Phase 1 and the 21.7 tok/s stock baseline.
#
#   bench/oracle/run_llamacpp.sh [extra llama-server args...]
#
# Environment:
#   LLAMA_CPP_DIR   llama.cpp checkout with build/bin   (default ~/llama.cpp)
#   DOLI_MODEL_DIR  model directory                     (default ~/models)
#   ORACLE_PORT     port                                (default 8099)
#   ORACLE_CTX      context length                      (default 65536)
set -euo pipefail

LLAMA_CPP_DIR="${LLAMA_CPP_DIR:-$HOME/llama.cpp}"
DOLI_MODEL_DIR="${DOLI_MODEL_DIR:-$HOME/models}"
ORACLE_PORT="${ORACLE_PORT:-8099}"
ORACLE_CTX="${ORACLE_CTX:-65536}"
EXPECTED_BUILD="12779"

server="$LLAMA_CPP_DIR/build/bin/llama-server"
model="$DOLI_MODEL_DIR/inkling-2-mini/Inkling-2-Mini-UD-Q4_K_M.gguf"

[[ -x "$server" ]] || { echo "llama-server not found at $server" >&2; exit 1; }
[[ -f "$model" ]]  || { echo "model not found at $model" >&2; exit 1; }

if ! "$server" --version 2>&1 | grep -q "build $EXPECTED_BUILD"; then
  echo "warning: oracle is pinned to llama.cpp build $EXPECTED_BUILD; found:" >&2
  "$server" --version 2>&1 | grep version >&2 || true
fi

export CUDA_DEVICE_ORDER=PCI_BUS_ID
exec "$server" \
  -m "$model" \
  -c "$ORACLE_CTX" -fa on -ctk q8_0 -ctv q8_0 -fit off -ngl 99 -b 512 -ub 128 \
  -ts 11,89 -ot "blk\.(19|2[0-3])\.ffn_.*exps.*=CUDA0" \
  --host 127.0.0.1 --port "$ORACLE_PORT" \
  -np 1 --no-webui \
  "$@"
