#!/usr/bin/env bash
# Fetches the model files a Doli install needs, on demand: only the chosen
# model's (deploy/models.md has the reasons for each file).
#
#   deploy/fetch-models.sh MODEL...     inkling | qwen4 | all
#   deploy/fetch-models.sh --check MODEL...   report what is present, fetch nothing
#
# The retrieval models (the aux engine's embedder and reranker, about 1.3 GB)
# come with every choice. Files already present at their full size are kept,
# so a rerun only fetches what is missing. Models go to $DOLI_MODEL_DIR, or
# ~/models. Needs the Hugging Face CLI (`hf`) and python3.
#
#   inkling   Inkling 2 Mini: model, drafter, vision           about 18 GB
#   qwen4     Qwen4 35B-A3B: model (3 shards, merged), MTP
#             drafter, vision                                   about 36 GB,
#             plus 33 GB free while the shards are merged
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
DIR="${DOLI_MODEL_DIR:-$HOME/models}"
CHECK=0
if [[ "${1:-}" == "--check" ]]; then CHECK=1; shift; fi
[[ $# -gt 0 ]] || { sed -n '2,16p' "$0" | sed 's/^# \{0,1\}//'; exit 2; }

want_inkling=0 want_qwen4=0
for m in "$@"; do
  case "$m" in
    inkling) want_inkling=1 ;;
    qwen4) want_qwen4=1 ;;
    all) want_inkling=1 want_qwen4=1 ;;
    *) echo "fetch-models: unknown model '$m' (inkling, qwen4 or all)" >&2; exit 2 ;;
  esac
done

if [[ $CHECK -eq 0 ]] && ! command -v hf >/dev/null; then
  echo "fetch-models: the Hugging Face CLI is missing; install it with:" >&2
  echo "  pipx install 'huggingface_hub[cli]'   (or: pip install -U huggingface_hub)" >&2
  exit 1
fi

missing=0
# have FILE BYTES: the file is there at its full size.
have() { [[ -f "$1" && "$(stat -c %s "$1")" -eq "$2" ]]; }
report() {  # report FILE BYTES
  if have "$1" "$2"; then echo "  present  $1"; else echo "  missing  $1 ($2 bytes)"; missing=1; fi
}

# fetch REPO PATH_IN_REPO DEST BYTES: one file, renamed to DEST.
fetch() {
  local repo="$1" src="$2" dest="$3" bytes="$4"
  if [[ $CHECK -eq 1 ]]; then report "$dest" "$bytes"; return; fi
  if have "$dest" "$bytes"; then echo "  present  $dest"; return; fi
  echo "  fetching $repo $src"
  mkdir -p "$(dirname "$dest")"
  hf download "$repo" "$src" --local-dir "$(dirname "$dest")" >/dev/null
  local got
  got="$(dirname "$dest")/$src"
  [[ "$got" == "$dest" ]] || mv "$got" "$dest"
  # Hugging Face's folders under the download dir, once empty.
  [[ "$src" == */* ]] && rmdir -p "$(dirname "$got")" 2>/dev/null || true
  have "$dest" "$bytes" || { echo "fetch-models: $dest has $(stat -c %s "$dest") bytes, expected $bytes" >&2; exit 1; }
}

echo "Models in $DIR"
echo "retrieval (aux engine):"
fetch Qwen/Qwen3-Embedding-0.6B-GGUF Qwen3-Embedding-0.6B-Q8_0.gguf "$DIR/qwen3/Qwen3-Embedding-0.6B-Q8_0.gguf" 639150592
fetch ggml-org/Qwen3-Reranker-0.6B-Q8_0-GGUF qwen3-reranker-0.6b-q8_0.gguf "$DIR/qwen3/qwen3-reranker-0.6b-q8_0.gguf" 639153184

if [[ $want_inkling -eq 1 ]]; then
  echo "inkling-2-mini:"
  D="$DIR/inkling-2-mini"
  fetch unsloth/Inkling-2-Mini-GGUF Mainline_Support/Inkling-2-Mini-UD-Q4_K_M.gguf_file "$D/Inkling-2-Mini-UD-Q4_K_M.gguf" 16610544608
  fetch unsloth/Inkling-2-Mini-GGUF Mainline_Support/dspark-Inkling-2-Mini-Q8_0.gguf_file "$D/dspark-Inkling-2-Mini-Q8_0.gguf" 503889952
  fetch unsloth/Inkling-2-Mini-GGUF mmproj-F16.gguf "$D/mmproj-F16.gguf" 639348160
fi

if [[ $want_qwen4 -eq 1 ]]; then
  echo "qwen4-35b-a3b:"
  D="$DIR/qwen4"
  fetch ggml-org/Qwen4-35B-A3B-GGUF mtp-Qwen4-35B-A3B-Q8_0.gguf "$D/mtp-Qwen4-35B-A3B-Q8_0.gguf" 2006806176
  fetch unsloth/Qwen4-35B-A3B-GGUF mmproj-F16.gguf "$D/mmproj-F16.gguf" 899283200
  MODEL="$D/Qwen4-35B-A3B-Q4_K_M.gguf"
  if [[ $CHECK -eq 1 ]]; then
    report "$MODEL" 32897853440
  elif have "$MODEL" 32897853440; then
    echo "  present  $MODEL"
  else
    # ggml-org cut the file into 3 shards by size; Doli reads single files.
    # Shard sizes are not checked here: the merge reads every header and
    # tensor, and the result's size is.
    for i in 1 2 3; do
      s="Qwen4-35B-A3B-Q4_K_M-0000$i-of-00003.gguf"
      [[ -f "$D/$s" ]] || { echo "  fetching ggml-org/Qwen4-35B-A3B-GGUF $s"; hf download ggml-org/Qwen4-35B-A3B-GGUF "$s" --local-dir "$D" >/dev/null; }
    done
    echo "  merging the shards into $MODEL"
    python3 -I "$ROOT/deploy/gguf-merge.py" "$D/Qwen4-35B-A3B-Q4_K_M-00001-of-00003.gguf" "$MODEL"
    have "$MODEL" 32897853440 || { echo "fetch-models: $MODEL has $(stat -c %s "$MODEL") bytes, expected 32897853440" >&2; exit 1; }
    rm -f "$D"/Qwen4-35B-A3B-Q4_K_M-0000[123]-of-00003.gguf
  fi
fi

if [[ $CHECK -eq 1 && $missing -eq 1 ]]; then exit 1; fi
echo "done"
