# Model files by phase

Every model file Doli reads lives under `~/models` (override with `DOLI_MODEL_DIR`). This page lists which files each milestone needs and how to fetch them. All files are public on Hugging Face. Install the CLI once with `pip install -U huggingface_hub`.

**For an install, use `deploy/fetch-models.sh inkling|qwen4|all`**: it fetches only the named model's files (and the retrieval models), checks their sizes, merges Qwen4's shards, and skips what is already there; `--check` lists what is missing. The commands below are what it runs, with the reasons.

Repo heads checked on 2026-12-02.

## Summary

| Needed by | File | Size | Source repo | Status |
|---|---|---|---|---|
| M1.0 onward | `inkling-2-mini/Inkling-2-Mini-UD-Q4_K_M.gguf` | 16.6 GB | `unsloth/Inkling-2-Mini-GGUF` (`Mainline_Support/`) | **Present** |
| M1.4 (MTP / speculative decoding) | `inkling-2-mini/dspark-Inkling-2-Mini-Q8_0.gguf` | 0.50 GB | `unsloth/Inkling-2-Mini-GGUF` (`Mainline_Support/`) | **Present** (fetched 2026-12-02) |
| M1.4 (optional, exact reference) | `inkling-2-mini/dspark-Inkling-2-Mini-BF16-mainline.gguf` | 0.75 GB | `unsloth/Inkling-2-Mini-GGUF` (`dspark/`) | Present (not used yet) |
| M1.5 (vision) | `inkling-2-mini/mmproj-F16.gguf` | 0.64 GB | `unsloth/Inkling-2-Mini-GGUF` (root) | To fetch before M1.5 |
| M2.3 (RAG embeddings) | `qwen3/Qwen3-Embedding-0.6B-Q8_0.gguf` | 0.64 GB | `Qwen/Qwen3-Embedding-0.6B-GGUF` | To fetch before M2.3 |
| M2.3 (RAG rerank) | `qwen3/qwen3-reranker-0.6b-q8_0.gguf` | 0.64 GB | `ggml-org/Qwen3-Reranker-0.6B-Q8_0-GGUF` | To fetch before M2.3 |
| Qwen4 (Q0 onward) | `qwen4/Qwen4-35B-A3B-Q4_K_M.gguf` (merged from 3 shards) | 32.9 GB | `ggml-org/Qwen4-35B-A3B-GGUF` | Fetched 2026-12-17 |
| Qwen4 MTP drafter (Q5) | `qwen4/mtp-Qwen4-35B-A3B-Q8_0.gguf` (also `-Q4_0`) | 2.01 GB | `ggml-org/Qwen4-35B-A3B-GGUF` | Fetched 2026-12-17 |
| Qwen4 vision (Q6) | `qwen4/mmproj-F16.gguf` | 0.90 GB | `unsloth/Qwen4-35B-A3B-GGUF` | Fetched 2026-12-17 |

Phase 3 (frontend) needs no model files.

## Which layout: mainline, not Unsloth

The unsloth repo has two layouts of the same weights:

- **Root files**: Unsloth's own looped layout, for Unsloth's llama.cpp fork and Unsloth Studio.
- **`Mainline_Support/` files**: the `inkling2_loop` layout that mainline llama.cpp reads. They are named `*.gguf_file` so tools don't mix the two, and need renaming to `.gguf`.

Our local Q4_K_M is the mainline file: it is 16,610,544,608 bytes, the `Mainline_Support/` size, and the oracle (mainline build 12779) loads it. Doli follows mainline tensor names, so **every Inkling add-on must also be the mainline format**.

## Phase 1, before M1.4: speculative-decoding drafter

The spec calls this the "MTP drafter". What ships is Inkling's own 3-layer block drafter (block size 8), converted to llama.cpp's **DSpark** format (`general.architecture = dflash`, 54 tensors):

- It has no embedding table or LM head of its own; it uses the main model's. This fits spec 5.7, which places it on the Titan V next to the LM head.
- It reads hidden states from inside the looped layers, so the loop schedule (M1.1) must expose them.
- Mainline llama.cpp supports it through PR [#32218](https://github.com/ggml-org/llama.cpp/pull/32218). The PR is merged before build 12779, so the existing oracle build runs the drafter (`--spec-type draft-dspark -md <drafter>`). The separate checkout below is not needed.
- Unsloth measured about 1.1–1.2× over no drafter on that PR, with greedy decoding. This is a low bar for our auto-disable rule (spec 5.7).

```bash
cd ~/models/inkling-2-mini
hf download unsloth/Inkling-2-Mini-GGUF \
    Mainline_Support/dspark-Inkling-2-Mini-Q8_0.gguf_file --local-dir .
mv Mainline_Support/dspark-Inkling-2-Mini-Q8_0.gguf_file dspark-Inkling-2-Mini-Q8_0.gguf

# Optional: BF16 projections, byte-exact to the source checkpoint, for the CPU reference check
hf download unsloth/Inkling-2-Mini-GGUF \
    dspark/dspark-Inkling-2-Mini-BF16-mainline.gguf_file --local-dir .
mv dspark/dspark-Inkling-2-Mini-BF16-mainline.gguf_file dspark-Inkling-2-Mini-BF16-mainline.gguf
```

Do **not** use the root `dspark-Inkling-2-Mini-Q8_0.gguf` or `dspark/dspark-Inkling-2-Mini-BF16.gguf`. Those are the older Unsloth format, which has a padded `markov_w1` of [256, 201024], no `markov_w2`, and a different `ctx_mix`.

Not needed any more (kept for reference; PR #32218 is part of b12779). To build the drafter oracle from the PR in a separate checkout:

```bash
git clone https://github.com/ggml-org/llama.cpp ~/llama.cpp-dspark
cd ~/llama.cpp-dspark
git fetch origin pull/32218/head:inkling2-dspark && git checkout inkling2-dspark
cmake -B build -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES="70;86"
cmake --build build --config Release -j --target llama-server
```

## Phase 1, before M1.5: vision projector (mmproj)

The repo's mmproj files are the same for both layouts. Take **F16**. Spec 5.4 places vision on the 3080 Ti, but F16 keeps the option of moving it to the Titan V, which has no BF16 hardware.

```bash
cd ~/models/inkling-2-mini
hf download unsloth/Inkling-2-Mini-GGUF mmproj-F16.gguf --local-dir .
```

The vision oracle is stock llama.cpp b12779: `llama-server ... --mmproj ~/models/inkling-2-mini/mmproj-F16.gguf`, or `llama-mtmd-cli --mmproj ... --image ...`. At 610 MiB it is larger than the spec's earlier 350 MiB Q8 estimate; spec 5.4 has been updated.

## Phase 2, before M2.3: retrieval models

These run on the CPU in the aux engine role. They are not the bge-m3 that the other project runs on the Titan V.

```bash
mkdir -p ~/models/qwen3 && cd ~/models/qwen3
hf download Qwen/Qwen3-Embedding-0.6B-GGUF Qwen3-Embedding-0.6B-Q8_0.gguf --local-dir .
hf download ggml-org/Qwen3-Reranker-0.6B-Q8_0-GGUF qwen3-reranker-0.6b-q8_0.gguf --local-dir .
```

Qwen does not publish an official reranker GGUF. The ggml-org conversion is the one llama.cpp's own reranking docs use.

## Checking what is present

`doli-inventory <file>` parses any of these files and prints its metadata and tensor table. Model tests for these add-ons, added in M1.4, M1.5 and M2.3, will skip with a message when the file is missing.

## Qwen4-35B-A3B (spec qwen4, milestone Q0)

Repo heads checked on 2026-12-17. Choice and reasons: spec qwen4 3.1 [decision 2026-12-17]. ggml-org's Q4_K_M is cut into 3 shards by size only (the first holds just the metadata), so it is merged into one file; Doli reads only single files.

```bash
mkdir -p ~/models/qwen4 && cd ~/models/qwen4
hf download ggml-org/Qwen4-35B-A3B-GGUF \
    Qwen4-35B-A3B-Q4_K_M-00001-of-00003.gguf Qwen4-35B-A3B-Q4_K_M-00002-of-00003.gguf \
    Qwen4-35B-A3B-Q4_K_M-00003-of-00003.gguf \
    mtp-Qwen4-35B-A3B-Q8_0.gguf mtp-Qwen4-35B-A3B-Q4_0.gguf --local-dir .
hf download unsloth/Qwen4-35B-A3B-GGUF mmproj-F16.gguf --local-dir .

# one file; then the shards can go (byte-identical to llama.cpp's llama-gguf-split --merge)
python3 ~/Doli.cpp/deploy/gguf-merge.py Qwen4-35B-A3B-Q4_K_M-00001-of-00003.gguf Qwen4-35B-A3B-Q4_K_M.gguf
rm Qwen4-35B-A3B-Q4_K_M-0000?-of-00003.gguf
```

Name the files with explicit names as above: `hf download` 2.4 ignores `--include` patterns when any file name is also given.

- **Architecture** `qwen4exp`, 40 trunk layers; the `mtp-*` sidecars hold the MTP block as layer 40 plus copies of the embedding table and LM head, which Doli does not load (the model shares the main ones).
- **Do not** take ggml-org's mmproj: it is Q8_0 only. Unsloth's F16 projector is the same encoder.
- **Oracle:** llama.cpp release **b13415** (first build with `qwen4exp` support is PR #33626, merged 2026-12-03), the prebuilt `llama-b13415-bin-ubuntu-cuda-12.8-x64` from the release page, kept in `~/llama.cpp-qwen4-bin`. The Inkling oracle stays b12779 in `~/llama.cpp`. The source checkout was not used because GitHub's git transfers kept failing on this link; the headers that `bench/oracle/expert_usage.cpp` needs are fetched per file from the tag.
