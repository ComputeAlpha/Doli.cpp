#!/usr/bin/env bash
# Qwen4 layer-by-layer check against llama.cpp b13415 (spec qwen4 14, Q1;
# the criterion decided 2026-12-17). For each captured case (or the ones
# named), dumps llama.cpp's residuals on the CPU, runs Doli's CPU reference
# with llama.cpp's rounding and each layer on llama.cpp's input, and compares
# the layers' updates (layer_check.py).
#
#   bench/oracle/layer_check.sh [CASE...]      # default: chat_tool_call chat_hello agent_read_edit
#
# Environment:
#   LLAMA_CPP_QWEN4_DIR  b13415 release (default ~/llama.cpp-qwen4-bin)
#   DOLI_MODEL_DIR       model directory (default ~/models)
#   DOLI_BUILD           build directory (default build)
#   WORK                 scratch directory (default a new mktemp -d)
set -euo pipefail
root="$(cd "$(dirname "$0")/../.." && pwd)"
L="${LLAMA_CPP_QWEN4_DIR:-$HOME/llama.cpp-qwen4-bin}"
model="${DOLI_MODEL_DIR:-$HOME/models}/qwen4/Qwen4-35B-A3B-Q4_K_M.gguf"
build="${DOLI_BUILD:-$root/build}"
work="${WORK:-$(mktemp -d)}"
mkdir -p "$work"
oracle="$root/eval/oracle/llamacpp-b13415-qwen4-cpu/generations"
cases=("$@")
[[ ${#cases[@]} -gt 0 ]] || cases=(chat_tool_call chat_hello agent_read_edit)

dump="$work/tensor_dump"
if [[ ! -x "$dump" ]]; then
  g++ -O2 -std=c++17 -Wno-deprecated-declarations "$root/bench/oracle/tensor_dump.cpp" -I"$L/include" -L"$L" \
    -lllama -lggml -lggml-base -Wl,-rpath,"$L" -o "$dump"
fi

status=0
for c in "${cases[@]}"; do
  echo "=== $c"
  text="$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))["prompt_text"], end="")' "$oracle/$c.json")"
  rm -rf "$work/$c" && mkdir -p "$work/$c/llama" "$work/$c/doli"
  "$dump" --model "$model" --backends "$L" --text "$text" --special --fa on --ngl 0 \
    --filter '^l_last-[0-9]+$' --out "$work/$c/llama" > /dev/null 2>&1
  DOLI_QWEN4_GGML_ROUNDING=1 "$build/bin/doli-validate" "$model" --dump-layers "$text" --dump-special \
    --dump-inject "$work/$c/llama" --dump-dir "$work/$c/doli" > /dev/null 2>&1
  python3 "$root/bench/oracle/layer_check.py" "$work/$c/llama" "$work/$c/doli" | tail -1 || status=1
done
echo "work: $work"
exit $status
