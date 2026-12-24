# Doli.cpp: Qwen4-35B-A3B Engine — Specification Addendum

Version 0.7 · 2026-12-17 · Status: planning baseline; nothing in this document is measured on this machine yet

Changes in 0.7: no work goes into making ports easy; non-CUDA ports are not merged; only CUDA 13 ports may be considered (17.7, 17.8).

Changes in 0.6: AVX-512 is mandatory for the CPU runtime; there is no AVX2 path (17.8).

Changes in 0.5: the 3080 Ti stays through the Qwen4 and GLM work, so the dual-card plan remains primary and the other configurations are prepared ahead; the CPU runtime is also the way for other people to try the project (new 17.8); the integrated-graphics trade-off is settled (17.3).

Changes in 0.4: every hardware configuration is in scope — both cards, either card alone, and CPU only — for Inkling and Qwen4, because the 3080 Ti is expected to leave this machine (sections 1, 2, 13, 14, 15 and the new section 17).

Changes in 0.3: the coding-agent client is the VS Code agent through an OpenAI-compatible endpoint, for Inkling and Qwen4; the Claude Code CLI and the Anthropic Messages endpoint are dropped (sections 1, 9.3, 11, 13, 14, 15).

Changes in 0.2: a `1m` context mode with rolling host-side KV (sections 3.2, 6.4, 6.7, 13, 14); the CPU is settled (section 2).

Addendum to `docs/doli_spec.md` (v0.3). It adds a second LLM graph, `qwen4`, to the existing engine, and the server and interface changes needed to serve whichever model was chosen at start-up. Inkling 2 Mini stays supported and must not regress.

Conventions, as in the main spec:

- **[verify]** a fact from public model documentation, to be confirmed against the actual files in milestone Q0.
- **[estimate]** a number derived by calculation, not measurement.
- **[decision]** a choice made here that can be revisited. Decisions dated 2026-12-11 were made by the owner.

Section numbers prefixed with "main" refer to `doli_spec.md`.

---

## 1. Goals and non-goals

### Goals

1. Run Qwen4-35B-A3B (Q4_K_M GGUF) across the RTX 3080 Ti and the Titan V at a **256K context** with the highest achievable decode rate, using host RAM for what does not fit in VRAM. **[decision 2026-12-11]** Also provide a **1M context** mode in which the attention caches roll out to host RAM and are read back on demand; both modes are built and tested. **[decision 2026-12-17]**
2. Bind the model at application start-up. The server and the interface serve the chosen model and adapt to the parameters it reports; there is no model switch at run time. **[decision 2026-12-11]**
3. Serve the VS Code agent through an OpenAI-compatible endpoint, in addition to the existing web interface, **for both Inkling 2 Mini and Qwen4**. **[decision 2026-12-17]** This replaces the earlier plan to serve the Claude Code CLI.
4. Make the chat format a property of the model, not of the server: the engine renders prompts and splits output into reasoning, text and tool calls for any supported model. **[decision 2026-12-11]**
5. Keep speculative decoding with the model's own MTP head in scope. **[decision 2026-12-11]**
6. Add prefix rewind and parked sessions, which the model's fixed-size recurrent state makes cheap, so that agent traffic rarely pays a cold prefill.
7. Build every new mechanism so GLM-5.3-Flash can reuse it later (section 16).
8. Run both models on whatever hardware is present: both cards, either card alone, or the CPU alone, each implemented and evaluated. **[decision 2026-12-17]** The 3080 Ti will move to another machine at some point after the Qwen4 and GLM work, while the platform is in use, leaving the Titan V alone until a later GPU upgrade; the support is built ahead so nothing has to be reopened then. The CPU-only runtime also lets people without this exact hardware try the project (section 17).

### Non-goals

- Switching models while the application runs, or holding two LLMs at once.
- A generic graph executor. Each model keeps a hand-written forward pass; only kernels and plumbing are shared (section 5.1).
- The Claude Code CLI as a client, and an Anthropic Messages endpoint. **[decision 2026-12-17]** Claude Code stays in use with hosted models only; nothing in Doli depends on it.
- Changes to the aux role. `Qwen3-Embedding-0.6B-Q8_0.gguf` and `qwen3-reranker-0.6b-q8_0.gguf` stay on the CPU for retrieval, unchanged.
- GLM-5.3-Flash itself, and any NVMe weight tier.

### Amendment to the main spec

Main 1, non-goal "Model fallback to other architectures. The engine targets `inkling2_loop` only" becomes: "The engine targets the graphs it ships (`inkling2_loop`, `qwen4`), one per run, chosen at start-up."

---

## 2. Platform baseline and neighbours

Unchanged from main 2 except where noted.

| Item | Value |
|---|---|
| CPU | Ryzen 9 9950X, 16 cores, AVX-512. It replaces the Ryzen 5 9600X of main 2 before this work starts **[decision 2026-12-17]** |
| RAM | 64 GB DDR5-6000 |
| GPU 0 | RTX 3080 Ti, sm_86, 12 GB, PCIe Gen 4 x8 |
| GPU 1 | Titan V, sm_70, 12 GB, PCIe Gen 3 x4 (about 2.5 GB/s host to device, main 5.3) |
| Toolchain | Driver branch 580, CUDA 12.8, GCC 13, C++20 |

**Expected change [2026-12-17]:** the 3080 Ti leaves this machine later, most likely after the Qwen4 and GLM-5.3-Flash work. Both cards are the primary configuration for all targets in sections 6 and 13; section 17 covers the others.

**Neighbours stay as they are for Inkling [decision 2026-12-11]:** the displays on the 3080 Ti, the other project's bge-m3 on the Titan V, and the aux engine on the CPU. Free VRAM measured at engine start in M1.3: 10,828 MiB (3080 Ti) and 10,216 MiB (Titan V). With the planner's 400 MiB reserve per card, the budget is **10,428 + 9,816 = 20,244 MiB**.

---

## 3. Model facts: Qwen4-35B-A3B

**[verified Q0 2026-12-17]** Every row was checked against the GGUF files (`doli-inventory`), the official `config.json` and model card, and llama.cpp b13415's `src/models/qwen4exp.cpp`, the oracle (Q0 report: `docs/reports/q0-foundation.md`). Rows that changed are marked *corrected*. GGUF architecture name: `qwen4exp`.

| Property | Value |
|---|---|
| Parameters | 35B with about 3B active per token, plus a 20B n-gram embedding table and a 2B MTP module |
| Layers | 40: the block "3 Gated DeltaNet layers, then 1 Qwen Sparse Attention (QSA) layer" repeated 10 times. QSA layers are 3, 7, …, 39 (0-based) |
| Hidden size | 2,048 |
| MoE | 256 routed experts per layer, 8 routed per token (softmax over all 256, then the 8 weights renormalised), plus 1 shared expert with its own sigmoid gate (`ffn_gate_inp_shexp`, one value per token); expert intermediate size 512, SiLU-gated |
| Gated DeltaNet (GDN) | 32 value heads, 16 query/key heads, head dimension 128; one fused `attn_qkv_gate` projection (q, k, v and the output gate z); causal convolution of kernel 4 over the 8,192 q/k/v channels; L2-normalised q and k; decay `-exp(A)·softplus(α + dt_bias)`, `β = sigmoid`; RMS-normed output with a **sigmoid** gate (Qwen3-Next uses SiLU). State 2 MiB per layer in FP32, 60 MiB for all 30 layers, plus 3 × 8,192 convolution values per layer |
| QSA | 16 query heads, 2 KV heads, head dimension 256. The query projection holds query and output gate interleaved per head (sigmoid gate on the attention output); RMS norm on q and k per head. Each query attends to the top 512 blocks of 4 tokens (2,048 tokens) plus its own incomplete block (up to 3 tokens). Nothing else is forced in: no sink and no local window |
| Positions *(corrected)* | Interleaved M-RoPE ("IMRoPE"), rotating 64 of the 256 head dimensions (partial rotary factor 0.25), sections [11, 11, 10] pairs for time, height and width, base 10,000,000. Text tokens use the same position on all three axes. The indexer's queries and pooled keys are rotated the same way |
| QSA indexer | 4 query heads, 1 key head, key dimension 128. A block's key is the mean of its 4 tokens' raw keys, then RMS-normed, then rotated at the block's first position. Score = Σ over the 4 heads of ReLU(q·k) / √128, unweighted. Blocks become visible when complete; the top 512 visible blocks are selected per query |
| N-gram embeddings *(corrected)* | A table of 160,003,584 rows × 128 values in 16 hash heads (8 for bigrams, 8 for trigrams, about 10M rows each), read at the input of layer **1** (0-based; the model card's "layer 2" counts from 1). Each token gathers 16 rows (2,048 values), which go through a key and a value projection; a per-stream gate (signed square root of a scaled dot product with the residual, then sigmoid) scales the value; a depthwise causal convolution (kernel 4, dilation 3, over 4 × 2,048 channels, SiLU) runs on the gated value; both are added to the residual. Convolution history: 9 positions × 8,192 values |
| Residual path *(corrected)* | Hyper-connections: 4 residual streams of 2,048, rank 256. Before the token mixer and before the MoE of each layer, the streams are RMS-normed per stream, a low-rank bottleneck (8,192 → 256, SiLU, → 8,192) gates them with a sigmoid, and their mean is the block input; the block output is added back to every stream with its own weight 2·sigmoid(inject). The final mixer replaces the output norm. The residual is 8,192 values per token |
| MTP | One block (a QSA layer with its own indexer, plus a 256-expert MoE), fed by `eh_proj([RMS(embedding(next token)); RMS(trunk residual)])` per stream; it **uses the main model's embedding table and LM head** (`mtp_use_dedicated_embeddings = false`). Trained for several steps; each step feeds its own residual to the next. Updated by Qwen on 2026-12-07 (mean accepted length 2.5 → 3.1 at 3 draft tokens in Unsloth's measurement) |
| Vision | 27-layer encoder, width 1,152, 16 heads, FFN 4,304 (GELU, tanh form), LayerNorm with bias; patch 16 with 2 temporal slices; learned 48 × 48 position grid, bilinearly resized; 2D rotary positions in every block; 2 × 2 merge to a 2-layer MLP projector (`qwen3vl_merger`) to 2,048. No deepstack. Separate mmproj file, 0.84 GiB in F16 |
| Vocabulary | 248,320 (padded). Pre-tokenizer `qwen4`: the Qwen3.5 split pattern (Qwen2's with combining marks `\p{M}` kept in letter runs) and **ignore_merges** (a pre-token that is itself a vocabulary entry is not merged further). EOS `<\|im_end\|>` 248046; the n-gram reset token is 248044; image token 248056 |
| Context | 1,048,576 tokens native |
| KV cache *(corrected)* | Neither the model card nor the configuration says the model was trained for an NVFP4 KV cache or FP8 indexer keys. The KV precision is Doli's choice and its quality is measured (6.4) |
| Licence | Apache 2.0 |

### 3.1 Files

**[decision 2026-12-17]** ggml-org's `Qwen4-35B-A3B-Q4_K_M`, merged into **one file** with `llama-gguf-split --merge` (open decision 1 in section 15, closed). Reasons, against Unsloth's `UD-Q4_K_M`:

- ggml-org splits by size only: shard 1 holds only metadata and the other two cut across tensors, so merging loses nothing. Unsloth's split has one purpose, to keep the n-gram table in its own file so it can be swapped for a more precise one. Doli can offer the same as an optional override flag later, without two files.
- ggml-org's routed experts are all Q4_K: 16.9 GiB. Unsloth's are a mix of Q4_K, IQ4_XS, Q5_K and Q6_K tuned with an imatrix: 19.3 GiB, which would put 2.4 GiB more experts in host RAM and need an IQ4_XS kernel. The n-gram table is IQ4_NL in both.
- The cost is no imatrix. If the Q1 oracle comparison shows a quality gap that matters, Unsloth's file is the fallback; the engine reads either.

| File | Size | Notes |
|---|---|---|
| `qwen4/Qwen4-35B-A3B-Q4_K_M.gguf` (merged from 3 shards) | 30.63 GiB of tensors | Routed experts Q4_K 17,280 MiB; attention, GDN, shared experts, router and hyper-connections (Q8_0, BF16, F32) 2,066 MiB; LM head Q8_0 515 MiB; token embeddings Q8_0 515 MiB; n-gram table (`per_layer_token_embd.weight`) **IQ4_NL** 10,987 MiB *(corrected: was Q5_0, 13.11 GiB)* |
| `qwen4/mtp-Qwen4-35B-A3B-Q8_0.gguf` | 1.87 GiB | ggml-org sidecar, updated MTP of 2026-12-07. The MTP block is 873 MiB; the rest is copies of the embedding table and LM head, which Doli does not load (the main model's are shared). Q4_0 sidecar: 1.01 GiB |
| `qwen4/mmproj-F16.gguf` | 0.84 GiB | Unsloth's F16 projector (ggml-org ships Q8_0 only) |

Derived sizes:

- One routed expert: 17,280 MiB / (40 × 256) = **1.69 MiB**. One layer's routed experts: **432 MiB**.
- Expert bytes read per token: 40 × 8 × 1.69 MiB = 540 MiB, plus the shared experts (1 MiB per layer).
- The VRAM core (experts, base weights, LM head) is **19,861 MiB** *(was 20,440)*; the token embeddings stay in host RAM as for Inkling.
- One n-gram row: 128 values in IQ4_NL (4 blocks of 18 bytes) = 72 bytes. A token gathers 16 rows: 1.1 KB.

### 3.2 KV cache and state arithmetic

Only the 10 QSA layers keep a per-token cache. One layer stores K and V for 2 heads × 256 dims: 1,024 values per token. The indexer adds one 128-value key per 4 tokens.

| Storage | Bytes per token per QSA layer (K+V, + indexer) | All 10 layers at 64K | at 256K | at 1M |
|---|---|---|---|---|
| FP16 K/V, FP16 indexer | 2,048 + 64 | 1,320 MiB | 5,280 MiB | 21,120 MiB |
| 8-bit K/V (Doli's Q8_0 rows), FP8 indexer | 1,088 + 32 | 700 MiB | 2,800 MiB | 11,200 MiB |
| NVFP4 K/V (36 bytes per 64 values), FP8 indexer | 576 + 32 | 380 MiB | **1,520 MiB** | **6,080 MiB** |

At 1M in NVFP4 the two parts are very different in size: the K/V rows are 5,760 MiB, the indexer keys only 320 MiB. Section 6.4 uses that.

**Measured in Q3:** Doli's NVFP4 rows carry an f32 scale per head row (so every UE4M3 sub-block scale stays in its normal range for small V rows): 592 bytes per token per layer; FP8 indexer keys carry an f32 scale per key: 33 bytes per token. That is 1,563 MiB at 256K. Q8 rows (FP16 scale per 32 values) are 1,088 bytes: 2,802 MiB at 256K. Raw indexer keys are kept only for the incomplete block.

vLLM reports about 8 GiB of NVFP4 cache per 1M tokens, which would be 2,048 MiB at 256K. The computed figure is lower; the difference is expected to be allocation granularity. The planner uses measured sizes.

Fixed-size state: GDN 60 MiB (FP32), GDN convolution history 2.8 MiB (30 layers × 3 × 8,192), n-gram convolution history 0.3 MiB (9 × 8,192) **[verified Q0]**.

The indexer needs only the pooled key of each complete block, plus the raw keys of the current incomplete block (at most 3). llama.cpp stores a raw and a pooled slot for every token; Doli's layout follows the table above.

**The MTP block keeps a cache too [verified Q0]:** it is a QSA layer with its own indexer, so the drafter adds one layer's cache at the same size per token: 152 MiB at 256K in NVFP4, 608 MiB at 1M.

**Consequence for speed.** QSA reads 2,048 selected tokens per query whatever the context length, so decode attention cost is flat. Only the indexer scan grows: at 256K it reads 65,536 block keys per layer, about 84 MB per token over all 10 layers in FP8; at 1M, 262,144 keys per layer and about 335 MB per token **[estimate]**.

---

## 4. Launch-time model selection

**[decision 2026-12-11]** The model is chosen when the application starts.

| Layer | Behaviour |
|---|---|
| Server config | New top-level key `model`: a profile name (`inkling-2-mini`, `qwen4-35b-a3b`). A profile supplies the model, drafter and mmproj paths, the default context mode, and how settings map to engine flags. Unknown names are a configuration error |
| Engine | `doli-engine --role llm --model FILE` as today. The engine reads `general.architecture` from the GGUF and builds the matching graph, so a wrong flag cannot load the wrong forward pass. Unknown architectures exit with status 3 |
| IPC | `hello` and `status` gain additive fields (section 9.1). `protocol` stays 1 |
| Server | Reads the model's capabilities from `hello` once the engine is ready and serves only that model. Settings are stored per model profile. `set_mode` and `POST /api/system/context-mode` accept only the modes the model reports |
| Interface | Reads capabilities from `GET /api/system` and shows or hides controls and analytics views accordingly (section 11) |
| Switching | Stop the application, change `model`, start it again. **[verified Q7]** The systemd template's instance is the Unix user (`doli-server@$USER`), so the profile stays in the config file; `doli-server --model PROFILE` overrides it for one run (`deploy/install.md`, "Choosing the model") |

Chats are not tied to a model: a chat started under one model can continue under another, with a full prefill on its first turn. Runs record the model that produced them.

---

## 5. Engine changes

### 5.1 Structure

Rule: **share the leaves, specialise the graph.** Kernels, loaders, samplers and transport are shared. Each model has its own model binding, session, engine and planner inputs.

| Module | Change |
|---|---|
| `graph/session.h` (new) | The model-neutral part of `inkling::Session` (decode, reset, position, input rows) moves here |
| `graph/decode_session.h` (new) | What the generation loop needs from a GPU session: prefill, `step` with top-k, `verify` and `commit`, features for a drafter, telemetry frames, snapshot and restore. `inkling::CudaSession` and `qwen4::CudaSession` implement it |
| `runtime/generator`, `mtp/speculative` | Take the interface instead of `inkling::CudaSession&` |
| `graph/qwen4/` (new) | `model` (hyperparameters, weight binding), `cpu_session` (reference), `cuda_model`, `cuda_session`, `engine` |
| `backend/cuda/` | New shared kernels (5.2). Existing kernels unchanged |
| `backend/cpu/` | Fast Q4_K/Q6_K expert mat-vec for CPU-executed experts (6.3) |
| `gguf/` | Split-file GGUF (`-0000N-of-0000M`) if the chosen build is sharded; range reads that do not leave device-resident tensors in the page cache |
| `placement/` | Shared device, budget and plan-JSON types; a Qwen4 planner with per-expert tiers (6.2). The Inkling planner keeps its behaviour |
| `kv/` | NVFP4 row storage; per-block indexer keys; session parking (8.3). **[Q5]** Parking lives in the sessions (`park()`, a snapshot with the cache rows) and the generator (budget, LRU), not in `kv/` |
| `chat/` (new) | Per-model chat format: prompt rendering, output channel parser, tool-call grammar, turn-closing tokens, image placeholder (section 9) |
| `tokenizer/` | Qwen4 vocabulary and pre-tokenizer `qwen4` **[verified Q0]**: the Qwen2 splitter (already there for the aux models) with combining marks in letter runs, plus ignore_merges (section 3) |
| `mtp/` | A second drafter kind for the built-in MTP layer (section 8.4). **[done Q5]** `qwen4::MtpDrafter` (`graph/qwen4/mtp_drafter.h`) drives the MTP block inside `qwen4::CudaSession` (`mtp_draft`); the loop (`mtp/speculative`) is unchanged |
| `vision/` | Qwen4 encoder and projector (section 10) |
| `telemetry/` | Frame version 2 (section 12) |
| `tools/doli_engine.cpp` | Dispatch on architecture; per-model modes and flags |

### 5.2 New kernels

Every kernel gets a unit test against the CPU reference, as in main 5.9.

| Kernel | Notes |
|---|---|
| Q4_K and Q6_K mat-vec and tensor-core GEMM | The Inkling file holds no Q4_K tensors, and the CUDA matmul covers NVFP4, Q5_K and Q8_0 today. The exact type set comes from the Q0 inventory. Same approach as M1.5: weights split into FP16 parts that represent them exactly. **[done Q2]** Q4_K added; the chosen file has no Q6_K tensors, so none was built. For Qwen4 the prefill GEMM also splits the activations (`cuda::Weight::split_x`, below) |
| GDN decode step | Per head: decay and rank-1 update of the state, then the read. Bandwidth-light (2 MiB of state per layer). **[done Q2]** `gdn_recurrence`: one block per value head, the state row in registers; it also runs prefill, token by token, until Q4's chunked form. **[done Q4]** One warp per (head, 32 value columns), the state staged in shared memory for coalesced reads, the next token prefetched; same arithmetic |
| GDN chunked prefill | Chunkwise-parallel form of the delta rule, so a 1,024-token chunk does not run 1,024 sequential updates. Also serves speculative verification (8.4). **[not built, Q4; not needed, decision 2026-12-18]** The exact sequential recurrence takes 5% of prefill kernel time on each card (7% with the convolution); verification runs at most 8 tokens, where a chunked form gains nothing (Q4 report) |
| QSA indexer | Scores every block key for each query (a small GEMM over FP8 keys), then selects the top 512 blocks per query. **[done Q2]** `idx_pool`, `idx_select` (radix select, ties to the earlier block) over FP16 keys, the CPU reference's precision; FP8 keys come with Q3's K/V formats. **[done Q3]** FP8 keys (E4M3 and an f32 scale, 132 bytes); scoring in its own kernel, one thread per pooled key over the whole GPU (Q2's one block per query took 9 ms per layer at 256K decode); warp-aggregated radix select; prefill chunks over FP8 keys scored on tensor cores (queries in two FP16 parts, f32 accumulation, ≤ 10⁻⁶ relative), which keeps the prefill rate nearly flat with depth. A real chunked QSA (Q4) remains to be done. **[done Q4]** Decode: one coalesced scoring pass (8 lanes per key) that also builds a 4,096-bin histogram of the scores; selection ranks only the threshold bin's keys, over many CTAs (bin, candidates per 2,048-block chunk, threshold, write), with a full radix as the fallback on overflow; same result and order as before |
| QSA attention | Attention over the gathered rows (2,048 tokens plus the partial block), for one query (decode) and for a chunk (prefill). Positions: interleaved M-RoPE on 64 of 256 dimensions (section 3) **[verified Q0]**. **[done Q2]** `qsa_prep`, `qsa_attention` (one block per query and head, FP16 K/V); chunked QSA stays in Q4. **[done Q3]** Split over the selected rows (flash-decoding): one block per 64 rows and KV head serves its 8 query heads, then a merge kernel; F16, Q8 and NVFP4 rows; rows read through a block table from VRAM or mapped host memory. **[done Q4]** Prefill chunks on tensor cores (`qsa_split_tc`: the 8 query heads as the m side of an m8n32k16 MMA, K/V staged as exact FP16 parts, queries and probabilities split high/low, f32 sums; ≤ 8.4·10⁻⁷ against the scalar kernel). Chunked QSA in the sense of one pass over the union of a chunk's selections is not built (not needed, decision 2026-12-18): below 256K the attention costs the same at any depth (Q4 report) |
| KV rows in NVFP4 | Encode on store, decode on read. There is no reference quantiser to match **[verified Q0]**: the model is not documented as trained for an NVFP4 cache (section 3), and llama.cpp stores K/V at the precision it is given. Doli's quantiser is judged by output quality against FP16 rows (6.4). **[done Q3]** With an f32 scale per head row (592 bytes per token per layer); Q8 rows (FP16 scale per 32 values, 1,088 bytes) added for the A/B; measured in 6.4 |
| N-gram path | Gated projection and short convolution on the GPU; hashing and row gather on the CPU (6.5). **[done Q2]** `ple_gate`, `ple_conv` |
| Gated residual read | RMS norm of four branches and the mix, fused. **[done Q2]** `hc_norm`, `hc_lowrank`, `hc_mix_out`, `hc_combine`, around two GEMMs; not yet fused into one kernel (Q4). **[Q4]** Not fused: the four kernels take 0.55 ms per decode step on the 3080 Ti and 0.47 ms on the Titan V (mostly `hc_norm`, which reads the four branches); launch gaps over the whole step are 1.1 ms (8%): CUDA graphs come as a separate step after Q5 [decision 2026-12-18, Q4 report decision 3] |

Per-architecture rule as in main 5.2: FP16 tensor-core paths on both cards; INT8 paths only on sm_86.

**Prefill precision [decision 2026-12-18, Q2 report decision 1].** Inkling's tensor-core GEMM rounds activations to FP16 once (M1.5). For Qwen4 that alone puts a third of the short cases outside the main 5.9 bands against the CPU reference (worst 1.45 likely, 2.31 plausible), because near-tie top-8 routing amplifies it, as in Q1. Qwen4's weights therefore set `cuda::Weight::split_x`: the activations are split into a high and a low FP16 part (one more MMA per tile), and each K block is summed in IEEE f32, since the tensor cores' in-MMA accumulation truncates (coarser on sm_86). GEMM error drops from 2·10⁻⁴ to 5·10⁻⁷ of the output scale on both cards. Inkling's kernels are unchanged (the flag defaults off). Between Doli's backends a case outside the main 5.9 bands is accepted when it has no decisive flip and `bench/oracle/tie_trace.py` traces its first divergence to a router tie narrower than 10⁻⁴ relative (Q2 report decision 2).

**Qwen4-specific paths [decision 2026-12-18].** Qwen4 gets its own kernels, planner and data paths wherever they gain performance or accuracy; reusing Inkling's is the default only when the gain would be marginal.

---

## 6. Memory and placement

### 6.1 Why the model does not fit in VRAM

The Q4_K_M core (experts plus everything else) is 19.96 GiB = 20,440 MiB. The budget is 20,244 MiB before KV, scratch and the drafter. **[decision 2026-12-11]** Q4_K_M is kept, and part of the experts live in host RAM.

**Measured in Q0:** the chosen file's core (routed experts 17,280, other trunk weights 2,066, LM head 515) is **19,861 MiB**, 579 MiB less than estimated. It still does not fit once KV, scratch and the drafter are counted, so the design stands; the tables in 6.6 are estimates to be recomputed by the Q3 planner from these sizes (with 1.69 MiB experts, the same shortfall leaves about 8% more experts resident).

### 6.2 Tiers

| Tier | Location | Used for |
|---|---|---|
| T0 | 3080 Ti VRAM | Its layers' base weights, the experts that fit, its QSA caches, LM head, drafter |
| T1 | Titan V VRAM | Its layers, all of their experts, its QSA caches |
| T2 | Pinned host RAM, read by the GPU across PCIe | Cold experts during prefill (streamed per chunk); QSA rows beyond the VRAM budget in `1m` mode (6.4); parked sessions |
| T3 | Host RAM, executed on the CPU | Cold experts during decode |
| Host tables | Host RAM | N-gram table, token embedding table |

**New: per-expert placement.** The Inkling planner moves a whole layer's expert tensor. With 465 MiB per layer and a shortfall of a few GiB, the Qwen4 planner ranks individual experts (1.82 MiB each) by expected use and keeps the most used in VRAM.

- **Initial ranking:** a usage table from a calibration run over the evaluation prompts, including code and tool-call prompts (`doli-calibrate --usage`, stored in `bench/calibration/`). It ranks on the routing of **generated tokens**: Q0 measured that prompt-token routing does not predict decode routing.
- **Re-ranking:** the server's expert-usage aggregates (main 6.2) feed an updated table. Experts move between tiers only between requests, never during a token (main 5.5, rule 2).
- **Titan V rule:** every layer placed on the Titan V keeps all its experts in VRAM. Its link is too slow to stream experts during prefill.

**[done Q3]** `qwen4::make_plan` (`graph/qwen4/placement.*`): the Titan V takes as many whole layers as fit, then each card fills its budget with its layers' experts, best decode count first across layers; the expert kernels read through per-expert pointer tables (`cuda::Weight::expert_ptr`; VRAM, mapped host memory for T2, null for T3). `doli-calibrate --usage` counts routing on Doli's own engine over 32 calibration prompts disjoint from Q0's (`bench/calibration/qwen4-usage-doli.json`, the tools' default). Scored on the Q0 capture's generated tokens, 60% resident leaves 12.7% of decode accesses cold and the 256k plan 3.0% (Q3 report).

### 6.3 Cold experts: how they run

| Path | Decode (1 token) | Prefill (chunk) |
|---|---|---|
| T3, CPU executes the expert | One round trip per layer that routes to a cold expert: the layer input and the routed ids come to the host, the CPU computes the cold experts' weighted sum, and it returns to the device | Used only for cold experts with few rows in the chunk |
| T2, GPU reads the expert from pinned host memory | 1.82 MiB across PCIe per cold expert | Cold experts with enough rows are copied once per chunk into a per-layer staging buffer on the 3080 Ti |

Which path each layer uses comes from the calibrated cost table (`doli-calibrate`), not from a fixed rule. Expected outcome **[estimate]**: T3 for decode, mostly T2 for prefill, with a row threshold below which the CPU runs the expert.

Decode cost model **[estimate]**, for the plan in 6.6 (4.7 GiB of experts in host RAM, all in the 3080 Ti's 24 layers):

- Uniform routing (worst case): 42% of those layers' routed experts are cold, about 81 expert evaluations and 147 MiB of weights per token.
- With usage-ranked placement the cold share of accesses is lower than the cold share of bytes. **Measured in Q0:** ranked by the routing of *generated* tokens (other prompts, held out), 60% resident on those layers leaves 17% of decode accesses cold (uniform: 40%), about 33 expert evaluations per token instead of 81; a ranking from prompt tokens does no better than uniform (`docs/reports/q0-foundation.md`).
- CPU time at 30–60 GB/s effective: 2.5–5 ms per token in the worst case, plus about 24 round trips at roughly 50 µs each.
- The same 147 MiB through T2 at about 12 GB/s would take about 12 ms, so T3 is the expected choice.

**Measured in Q3:** T3 wins at decode *and* prefill and is the default for both. At 256K both cards decode at 62.9 tok/s with T3 against 51.9 with T2, and a 32K prefill runs at 1,392 against 1,063 tok/s. The CPU runs while the GPU does the resident experts (an auxiliary stream and a host callback per layer with cold experts). The CPU uses f32 activations (weights decoded to f32 rows, bit-identical to the CPU reference and, at one or two tokens per expert, the fastest); Q8 activations, even in three residual levels, move router ties (Q3 report). A row threshold for prefill stays with Q4's cold-expert prefill policy.

**Measured in Q4:**
- Decode calls (≤ 8 tokens) go through a mailbox in mapped memory, polled by a pinned host thread instead of a host callback. The wait after the resident experts fell from 2.2 ms to about 0.8 ms per token at 262K (mean 35 µs per layer, median 5.6 µs).
- The CPU's multi-token kernel is register-tiled and aligned, and bit-identical to before.
- The row threshold is built (`t2_min_tokens`: cold experts with that many of a chunk's tokens run on the GPU from mapped memory) and left off. It halves the CPU's prefill work but leaves prefill unchanged, because the Titan V's stage paces the pipeline. Revisit in H1 [decision 2026-12-18, Q4 report decision 2]. **[H1]** On one card it pays when the link is fast: the engine times the host-to-device link at start-up, and at 8 GB/s or more uses a threshold of 96 tokens and 1,024-token chunks (3080 Ti alone, 13.3 GB/s here: +15% and +8% prefill). The Titan V's x4 link (3.3 GB/s) keeps every cold expert on the CPU. Two cards: still off (H1 report).

### 6.4 KV placement

Both modes store K/V rows as NVFP4 and indexer keys as FP8. Reasons for the format:

- *(corrected Q0)* The model is **not** documented as trained for an NVFP4 cache, so the format's quality cost is unknown. The A/B against FP16 rows on the evaluation set (as M1.3 did for 8-bit) is a gate, not a formality: if NVFP4 fails it, 8-bit rows are the fallback (2,800 MiB at 256K, about 1.3 GiB fewer resident experts).
- Attention decodes only 2,048 rows per query, so the format's decode cost is negligible.

**Measured in Q3 (A/B gate):** against F16 rows on 16K tokens of documents and of code, NVFP4 rows give next-token KL 0.024 / 0.011, mean NLL +0.0039 / +0.0022 nats (+0.4% / +0.7% perplexity) and change the arg-max at 6% / 2% of positions; Q8 rows give KL 0.0085 / 0.0030 and NLL +0.0010 / +0.0002, which is the model's floor for any small perturbation (FP8 indexer keys alone give the same KL with no NLL cost). In the per-case bands against the CPU reference NVFP4 leaves 11 of 16 short cases outside, Q8 7, F16 1. Which rows the modes use is pending (Q3 report decision 1); FP8 indexer keys stay.

**`256k` mode: everything in VRAM.** 1,520 MiB **[estimate]**; measured 1,563 MiB with NVFP4 rows (592 + 33 bytes per token per layer), 2,802 MiB with Q8 rows. No host reads on the attention path.

**`1m` mode: rolling host-side rows [decision 2026-12-17].** The VRAM budget for the caches stays what it is at 256K, so the expert placement does not change. What changes is what that budget holds:

| Part | Size at 1M | Where |
|---|---|---|
| Indexer keys, all blocks | 320 MiB | VRAM, always. Every query scans all of them, so they cannot leave the device |
| K/V rows | 5,760 MiB | About 1,200 MiB in VRAM (roughly 218K tokens' worth over the 10 layers); the rest in pinned host RAM |

How it works:

- **Writes** always go to VRAM. New tokens are never written to the host.
- **Roll-out:** when the VRAM row budget is full, storage blocks move to pinned host RAM. Below about 218K tokens nothing has rolled out and the mode behaves like `256k`.
- **Which blocks roll out:** the least recently selected, not the oldest. The existing spill lever (main 5.6) evicts oldest first; here that would evict the system prompt and tool list, which sit at the start of an agent's context and are selected constantly. The attention kernel counts selections per storage block; the counts drive roll-out and promotion.
- **On-demand reads:** rows of a host-resident block are read by the attention kernel straight from mapped pinned memory, the mechanism M1.3 built and tested for KV spill. No host round trip is added to the token.
- **Promotion:** a host block that keeps being selected moves back to VRAM, displacing the least recently selected one. Moves happen between forward passes, never during one.
- **Exactness:** a row read from the host is the same bytes as in VRAM, so output does not depend on where a block lives (test: reduced VRAM row budget against an all-VRAM run, bit-identical).
- **Titan V first:** its link is about five times slower than the 3080 Ti's, so in `1m` mode its margin (about 600 MiB in 6.6) is given to K/V rows before anything else.

**[done Q3]** 256-row storage blocks behind a per-layer block table; roll-out by least recent selection outside the chunk being written; promotion of host blocks selected in the last pass (at most 8 per pass, between passes); selection counts read only from three quarters of the VRAM blocks used, so below that `1m` costs what `256k` does. Bit-identical to the all-VRAM run (`HostKvIsExact`). The Titan V's margin is not yet given to rows (both cards use the same per-layer row budget). **[done Q4]**
- **Roll-out and promotion by a decayed selection score** (score × 0.875 + this pass's count).
  - A host block is promoted only at a score ≥ 96 that also exceeds twice its victim's, at most 2 per pass. A swap moves about 300 KB over PCIe, worth about 125 four-row host reads.
  - Q3's rule promoted 80 blocks per token under scattered selection and was slower than no promotion at all.
- **Staged host selections in prefill:** the distinct host row groups a chunk selects are gathered once into a 16,384-row VRAM stage, and the selections are rewritten to virtual rows past the block table's real blocks.
- **Measured:** 64.5 tok/s at 1.04M, 3.2 ms per token slower than empty (Q3: 34.4 tok/s); prefill 1,102 / 883 tok/s at 524K / 1.04M (Q4 report).

Cost per decoded token at a full 1M context **[estimate]**:

- Indexer scan and block selection over 262,144 keys per layer: about 1 ms over all 10 layers.
- Host reads, worst case (every selected row is in host RAM): 2,048 rows × 576 bytes = 1.18 MB per layer, 11.8 MB per token. That is about 1 ms on the 3080 Ti's six layers and 2–4 ms on the Titan V's four, more if small scattered reads fall well short of the link's bandwidth.
- Selection is expected to favour recent tokens and a stable set of older blocks, which the promotion rule keeps in VRAM. How concentrated it is gets measured in Q3 (section 12, selection statistics).

Prefill at long context reads more: a 1,024-token chunk selects up to 2,048 rows per query. The union of a chunk's host-resident selections is copied once into a per-layer staging buffer on the device and the queries read from there. In the worst case that is several hundred MiB per layer per chunk, which is slow through the Titan V's link; this is the main risk of the mode (section 15).

### 6.5 Host RAM budget

| Use | Size **[estimate]** |
|---|---|
| N-gram table, locked in RAM | 13.1 GiB |
| Cold experts (pinned for T2, read in place for T3) | 3.5–4.7 GiB |
| Token embedding table | about 0.4 GiB |
| Host-side K/V rows of the resident session, `1m` mode at full length | 4.5 GiB |
| Parked sessions (8.3), capped by size | up to 8 GiB |
| State snapshots (8.2), 16 × 60 MiB | 1.0 GiB |
| Vision weights and workspace | about 1.5 GiB |
| Aux engine (measured, Phase 1 gate) | 2.4 GiB |
| Server, PostgreSQL, desktop | about 6 GiB |
| **Total** | **about 42 GiB of 64 GiB** in `1m` mode with the parking budget full; about 37 GiB in `256k` mode |

The n-gram lookup hashes each token's bigram and trigram on the CPU **[verified Q0]**: with `t0` the token and `t1`, `t2` its predecessors, `h_n = XOR_{j<n} (t_j · m_j)` in wrapping 64-bit arithmetic (`m` = `ple.layer_multipliers`), and the row of head `i` is `h_n mod vocab_i + offset_i`. A missing predecessor, or anything at or before an EOS (token 248044) in the window, reads as 248044; image positions hash as the image token 248056, gathers the rows and uploads them with the token, in the same way the embedding table is handled for Inkling. After weights are uploaded, their file ranges are dropped from the page cache so the 33 GiB file does not occupy RAM twice.

### 6.6 Planned placement at 256K **[estimate]**

Split **[decision]**: layers 0–15 on the Titan V (QSA layers 3, 7, 11, 15), layers 16–39 on the 3080 Ti (QSA layers 19, 23, 27, 31, 35, 39), with the LM head and the drafter on the 3080 Ti. One hand-off per token (the hidden state and the residual branches the next layer reads), instead of Inkling's two.

| MiB | Titan V (layers 0–15) | 3080 Ti (layers 16–39) |
|---|---|---|
| Free at start-up (M1.3) | 10,216 | 10,828 |
| Reserve | 400 | 400 |
| Base weights (attention, router, shared expert, norms) | 560 | 840 |
| LM head | — | 400 |
| MTP drafter (Q4_K_M) | — | 1,230 |
| QSA caches, NVFP4, 256K | 608 | 912 |
| GDN state | 24 | 36 |
| Scratch (as Inkling, ubatch 1,024) | 577 | 577 |
| Routed experts in VRAM | 7,440 (all 16 layers) | 6,433 of 11,160 |
| **Margin** | **607** | **0 (filled by experts)** |

Result: **74.6% of expert bytes in VRAM**, 4,727 MiB in host RAM. Without the drafter: 81%, 3,497 MiB in host RAM. The planner computes the real plan from measured sizes; this table only shows that the plan is feasible and where the pressure is.

**Measured in Q3** (planner, no drafter, NVFP4 rows): the Titan V takes layers 0–16 with all their experts (442 MiB margin), the 3080 Ti layers 17–39 and the head with 4,425 of 5,888 experts; 1,463 experts (2,468 MiB, 14.3% of expert bytes) on the CPU. With Q8 rows: layers 0–15 / 16–39, 2,192 experts (3,699 MiB) on the CPU.

### 6.7 Context modes

| Mode | Use | KV | Notes |
|---|---|---|---|
| `64k` | Validation against the oracle, short chats | FP16 (1,320 MiB) | Same budget as 256k with NVFP4 |
| `256k` (default) **[decision 2026-12-11]** | Coding agents, long sessions | **Q8 rows [decision 2026-12-18]** (Q3 A/B: NVFP4 costs +0.3–0.7% perplexity; Q8 stays at the noise floor for 2–3% decode and 729 more CPU experts), FP8 indexer keys, all in VRAM | Target mode for the main speed and quality criteria |
| `1m` **[decision 2026-12-17]** | Whole-repository and very long sessions | NVFP4 rows **[decision 2026-12-18]** (half the host RAM and Titan V reads of Q8); indexer keys and about 1,200 MiB of rows in VRAM, the rest in host RAM (6.4) | Same expert placement as `256k`. Identical to `256k` until rows start to roll out at about 218K tokens. Costs 240 MiB more for indexer keys |

Which mode is the default is revisited after Q4: if `1m` measures the same as `256k` below 218K tokens, it can become the default **[decision pending measurement]**. **Measured in Q4:** `1m` is slightly faster below 218K (81.3 / 78.5 / 76.7 against 80.6 / 77.2 / 76.0 tok/s at 0 / 131K / 262K) because its NVFP4 rows leave about 530 more experts in VRAM, but it carries NVFP4's quality cost. **[decision 2026-12-18, Q4 report decision 1]** No single default: Doli's chat runs `256k` (Q8 rows), and the VS Code agent and any agent or API interface (`/v1/chat/completions`) run `1m` (NVFP4 rows). Q7's model profiles carry the mode per interface.

`set_mode` rebuilds in place as today. The drafter is a start-up flag, as today.

---

## 7. Execution

### 7.1 One decode step

```
host   : token → embedding row; bigram/trigram hashes → n-gram rows   (CPU, microseconds)
Titan V: layers 0–15                                                   (all experts resident)
hop    : hidden state and residual branches → 3080 Ti                  (staged through host memory)
3080 Ti: layers 16–39; cold experts via T3 round trips; head; top-k
host   : sampling, grammar, output parser
```

- The Titan V segment replays as one CUDA graph. The 3080 Ti segment is split into graphs at the layers that can route to a cold expert; layers whose experts are all resident join their neighbours' graph.
- Device and memory queries happen only at build and mode switch (main 5.3, rule 1).
- Each card's caches and state stay on that card.

### 7.2 Prefill

- Chunks of up to 1,024 tokens, pipelined across the two cards as in M1.5.
- GDN layers use the chunkwise kernel; QSA layers score the indexer for the whole chunk, select blocks per query and attend over gathered rows.
- Cost per token is expected to be nearly flat with context length up to 256K, unlike Inkling's global attention **[estimate]**. In `1m` mode beyond the roll-out point, chunks also stage their host-resident selections (6.4), so the rate falls with how scattered the selections are.
- Cold experts: section 6.3. Streaming 4.7 GiB per chunk through the 3080 Ti's link takes about 0.4 s **[estimate]**, which is as long as the compute. The row threshold and a larger chunk size where scratch allows are the levers.

### 7.3 Determinism

As main 5.9: kernels chosen by chunk shape only, no floating-point atomics, replay bit-exact for runs without prefix reuse. CPU-executed experts must give the same result whichever worker runs them (fixed partitioning, fixed summation order).

### 7.4 CPU threads

The decode path now depends on CPU workers, so thread placement is part of the design:

- A fixed pool for cold experts, pinned to physical cores, sized by calibration. More threads is not assumed to be faster.
- The threads that drive CUDA streams keep their own cores. Expert workers do not busy-wait on cores those threads use.
- The aux engine keeps its 6 threads on other cores. Retrieval already runs before the generation slot is taken (main 7.2).
- Vision encoding uses the expert pool's cores only when no generation is running.

---

## 8. Sessions

### 8.1 What the architecture allows

Inkling cannot rewind: its convolution and sliding-window state cannot be rolled back past the speculative window (main 5.8). Qwen4's sequence state is the QSA caches, which are append-only and can be truncated by position, plus about 60 MiB of GDN and convolution state. Saving that state at a position makes the position a rewind point.

### 8.2 Snapshots and rewind

- A snapshot holds the GDN state, the n-gram convolution state and the position (about 60 MiB), in host RAM. Positions are multiples of 4, so the indexer's pooled block keys stay valid.
- Taken: at the end of every prefill, at the end of the system prompt and tool list of a request, at the end of every turn, and every 8,192 tokens during long prefills. A ring of 16 is kept **[decision]**.
- A prompt that diverges from the held tokens is prefilled from the newest snapshot at or before the divergence point, not from zero. `reused_tokens` reports the position resumed from.
- This is what keeps an agent's context compaction, edited history or retried turn from costing a full prefill of the system prompt and tool list.

**[done Q5]** `DecodeSession::snapshot / restore / can_restore`, in `qwen4::CudaSession` (one card and both) and `qwen4::FastCpuSession`; the ring and the choice of resume point in `runtime::Generator` (`SessionCacheOptions`: ring 16, every 8,192 tokens; `GenerateOptions::snapshot_at` for the end of the system prompt and tool list, to be set by the chat layer in Q6/Q7). Measured: 63 MiB per snapshot. Differences from the text above:
- Any position works, not only multiples of 4: the indexer's partial block (its raw keys) is part of the snapshot, so pooled keys stay valid.
- A snapshot is valid until the session goes back below its position and writes again (epochs); the ring drops points past a rewind.
- The point at the end of a prompt keeps the next position's top 32 candidates, so an identical retried prompt prefills nothing (8 ms against 215 ms for the prompt in the test).
- `RunRecord` records `reuse_from` (`resident`, `snapshot`, `parked`) and `prefill_splits`; replay cuts the prefill at the same places, so it stays exact.

### 8.3 Parked sessions

Coding agents interleave conversations (a main loop, sub-agents, short side requests). With one resident session, each switch would prefill from zero.

- When a request shares no useful prefix with the resident session, that session's caches and state are copied to host RAM (T2) instead of being dropped. A 256K session is 1,520 MiB and a full 1M session 6,080 MiB; shorter sessions take proportionally less. A `1m` session's host-resident rows are already there and are not copied.
- Parked sessions share a size budget of 8 GiB, with at most 4 sessions **[decision]**, least recently used evicted first. A request is matched against the resident session and all parked ones; the longest common prefix wins.
- Restore cost is a host-to-device copy: about 0.1 s for a full session on the 3080 Ti's share, about 0.25 s for the Titan V's share **[estimate]**.

Snapshots to disk for restart (main 13, item 2) stay deferred.

**[done Q5]** `DecodeSession::park()`: a snapshot that also holds the cache rows below its position (host copies; in `1m` mode the host-resident rows are copied too, see the Q5 report). The generator parks the resident sequence when a request keeps less than half of it and it holds at least 512 tokens; budget 8 GiB, at most 4, LRU. Restore is exact (bit for bit) on one card, both cards and the CPU.

### 8.4 Speculative decoding with the MTP head

**[decision 2026-12-11]** In scope.

- The MTP layer drafts from the main model's last residual (all 4 hyper-connection streams, 8,192 values, before the final mixer) and the next token's embedding. It **uses the main embedding table and LM head [verified Q0]** (`mtp_use_dedicated_embeddings = false`), so only its 873 MiB block (Q8_0) is loaded. It is a QSA layer with its own cache (3.2). Each further draft step feeds the block's own output residual back as its input. It runs on the 3080 Ti next to the head.
- The existing draft-and-verify loop and its adaptive draft length are reused (main 5.7). Each verified token still reads close to a full set of routed experts, so short drafts (1–3) are expected to win.
- **Partial acceptance without a second pass:** `verify` runs the GDN layers in the chunkwise form from the pre-chunk state and does not write the state. `commit(n_keep)` applies only the kept tokens' updates. QSA rows beyond the kept tokens are truncated. The convolution state rolls back from its input history, as today.
- The drafter costs about 1.2 GiB of VRAM that would otherwise hold experts (6.6). The loop reports measured speed-up; when it stays below 1.0 the engine reports that the drafter should be disabled at the next start.
- Output is identical to plain decoding, as today.

**[done Q5]** Verify writes no recurrent state: it keeps each GDN layer's pre-convolution rows and gates, and `commit(n_keep)` replays the convolution and recurrence for the kept tokens (bit-identical to stepping them one by one). The MTP block is a QSA layer of the head stage (its cache, its own indexer) and catches up on every committed token. Measured on both cards, `256k`, Q8_0 block: output identical to plain decoding on every prompt; acceptance 0.78–0.89 at one draft, adaptive 1.38–1.74× over plain steps with the block loaded (Q5 report). The block costs 873 MiB of VRAM on the head card (about 650 experts move to the CPU), so plain steps are slower with it loaded; net figures are in the report. The Q4_0 block does not load (its mixer weights are Q4_0, which the CUDA matmul does not take). `Generator::drafter_pays()` is the 'disable at next start' signal: false once 256 rounds are measured and plain steps stay the fastest length.

---

## 9. Chat format and structured output

**[decision 2026-12-11]** The chat format is dynamic: it belongs to the model and lives in the engine, because the engine now serves two clients, Doli's own interface and the VS Code agent, and each supported model has its own format.

### 9.1 Capabilities in `hello` (additive)

| Field | Meaning |
|---|---|
| `model` | `id` (profile name), `architecture`, `file`, `quant` |
| `modes` | Context modes the engine accepts, with `max_ctx` and KV precision each |
| `chat_format` | Identifier of the format in use (`inkling2`, `qwen4`) |
| `capabilities` | `vision`, `drafter`, `structured_output`, `rewind`, `parked_sessions`, `reasoning` (how effort is controlled), `tool_calls` |
| `layout` | `layers`, `experts`, `experts_used`, attention layer indices, device split; for analytics views |
| `image` | Token limits and patch geometry |

### 9.2 Engine-side chat module

One implementation per format, behind one interface:

- **Render:** OpenAI-shaped messages, tools and reasoning options to prompt text, written directly from the Jinja template in the GGUF and matched against llama.cpp's rendering, as was done for Inkling. Qwen4's template, reasoning controls and tool-call syntax **[verified Q0]**: ChatML turns (`<|im_start|>role\n … <|im_end|>\n`, roles system, user, assistant, tool); the template always opens with a system turn `Reasoning effort is set to E.` (E = `xhigh`, `high` (default), `low` or `off`; `enable_thinking=false` means `off`), followed by the tool declarations, and a caller's own system message becomes a second system turn after it, so the effort line and tool list form a stable prefix ahead of the agent's system prompt; assistant turns are `<think>reasoning</think>content` and reasoning is kept in history by default (`preserve_thinking`), which helps prefix reuse; the generation prompt is `<|im_start|>assistant\n<think>`, plus `</think>` when the effort is `off`. Tool calls use the Qwen3-Coder XML form `<tool_call>\n<function=NAME>\n<parameter=ARG>\nVALUE\n</parameter>\n</function>\n</tool_call>`, with string values unquoted and others as JSON; arguments must be an object. Tool results are `tool` turns. Images are `<|vision_start|><|image_pad|><|vision_end|>`. Message text is tokenized without special tokens. Recommended sampling: thinking temperature 1.0, top-p 0.95, top-k 20; non-thinking 0.7, 0.8, 20 with presence penalty 1.5.
- **Output parser:** splits the token stream into channels (`reasoning`, `text`, `tool_call`) as it is generated. The Inkling parser moves from `server/chat/output_parser` into this module.
- **Grammar:** the tool-call constraint (JSON syntax and declared tool name within the top-32 candidates) in the format's own syntax.
- **Turn recipe:** the tokens that close a turn and the image placeholder, so prefix reuse works without the client knowing the format.

`generate` gains an optional `events: "structured"`. The engine then sends, instead of raw `token` events:

| Event | Fields |
|---|---|
| `delta` | `channel`: `reasoning` \| `text` \| `tool_call`; `text`; for tool calls `index`, `name`, `arguments_delta` |
| `done` | As today, plus `message`: the assembled content blocks |

Raw `token` events remain the default, so existing clients and recorded fixtures keep working.

### 9.3 OpenAI-compatible endpoint for the VS Code agent (server)

**[decision 2026-12-17]** The coding-agent client is VS Code's built-in agent, connected through its Custom Endpoint model provider. Local models are a documented feature of that provider: it works without a GitHub sign-in or a Copilot plan and can run offline.

Endpoints, on the same loopback port:

| Endpoint | Purpose |
|---|---|
| `POST /v1/chat/completions` | Chat Completions format, streaming (SSE) and non-streaming, with tool calls and image input |
| `GET /v1/models` | The one configured model, so VS Code can discover it from the base URL |

**[decision]** Chat Completions is the API type built first: it is the provider's default and the format most other tools speak. The provider also accepts the Responses and Anthropic Messages formats; a second format is added only if Chat Completions turns out to lose something that matters, such as reasoning display (open decision, section 15).

| Request | Mapping |
|---|---|
| `messages` (system, user, assistant with `tool_calls`, tool results, image parts) | Engine messages; images decoded by the server's existing image path |
| `tools`, `tool_choice` | Tool declarations and the grammar switch |
| `max_tokens`, `temperature`, `top_p`, `stop` | Sampler and stop settings; text stop sequences are matched on the output channel text |
| Reasoning effort, when the client sends it | The model's reasoning control, through the chat module |
| `model` | Accepted and echoed; the configured model always answers |

| Response | Source |
|---|---|
| `delta.content`, `delta.tool_calls` chunks, `finish_reason` | The engine's structured events (9.2) |
| Reasoning text | A separate `reasoning_content` field in the delta, never mixed into `content` **[verify]** that VS Code shows or ignores it cleanly. **[V0]** Whether the client sends it back no longer matters: the server restores omitted reasoning so prefix reuse holds. **[verified V0]** VS Code shows it, and sends it back within a turn as both `reasoning_content` and `reasoning` |
| `usage`, including cached prompt tokens | Engine counts; `reused_tokens` is reported as cached tokens |

Behaviour:

- **Pass-through.** VS Code owns the system prompt and the tools. Doli's persona, retrieval and agent loop do not apply to this endpoint.
- **Queue.** Requests share the one-generation-at-a-time queue (main 7.2). Parked sessions (8.3) keep interleaved conversations cheap.
- **Keep-alive.** While a request waits in the queue or prefills, the stream carries SSE comment lines so the client does not time out. VS Code's idle timeout is **[verify]**. **[verified V0]** Headers at once, then comments every 15 s through a 29 s cold prefill; **[verified V0, VS Code]** No total or first-token limit seen: a 57 s first token and a 443 s answer both completed.
- **No cache hints.** The format carries no cache markers, so prefix reuse rests on the engine's own snapshots (8.2) and parked sessions. How stable VS Code keeps its prompt prefix between turns is measured, not assumed **[verify]**. **[V0]** A client that resends the conversation unchanged reuses 92–99.9% per round under both models. In VS Code's session the rounds reused 96–99.9%; full prefills came only from changes to the prompt's head (effort line, a grown tool list as MCP servers start, VS Code's own summarisation request).
- **Records.** Runs are recorded with their telemetry and marked with their source, so they appear in the Runs and analytics views. They create no chat rows **[decision]**.

Client configuration (VS Code, `chatLanguageModels.json`), one entry per model profile:

| Field | Inkling 2 Mini | Qwen4 |
|---|---|---|
| `vendor` | `customendpoint`, on the provider group that lists the models **[V0]** | same |
| `url` | `http://127.0.0.1:8420/v1/chat/completions` **[V0]** | same |
| `apiType` | `chat-completions` | same |
| `toolCalling` | `true` (required, or the model is hidden from the agent) | `true` |
| `vision` | `true` | `true` |
| `contextWindow` | The running mode's length: 32K, 64K or 128K | 256K or 1M |
| `thinking`, reasoning-effort fields | Set from what the chat module reports | same |
| `editTools` | Chosen per model after testing which edit tool it drives reliably: not set (VS Code picks) | `["find-replace"]` **[V0]** |

The values come from `GET /api/system`, so the server can print a ready-made entry for the model it is serving. `chat.utilityModel` and `chat.utilitySmallModel` (titles, commit messages and other background tasks) are pointed at the same entry, or those requests go to a hosted model.

Limits on the VS Code side, from its documentation:

- Own models cover chat and utility tasks only. Inline completions, semantic search and embedding-based features still need a GitHub account and internet access.
- A model on `localhost` is available in local sessions, not in remote agent-host sessions (SSH, dev tunnel, WSL) unless an experimental setting is enabled.
- **The "Local" harness, the one that needs no sign-in, is deprecated and scheduled for removal in February 2027.** After that, own models run under the Copilot harness, which today needs the experimental `chat.agentHost.byokModels.enabled` setting and has its own sign-in requirements. This is the main risk of depending on this client (section 15).

## 10. Vision

- Qwen4's encoder (27 layers) and projector, from the separate mmproj file. Geometry and positional scheme **[verified Q0]**: 16-pixel patches, so one image token per 32 × 32 pixels after the 2 × 2 merge; a learned 48 × 48 position grid resized bilinearly to the image's patch grid; 2D rotary positions (head dimension 72, base 10,000) in every block (section 3). Resolution limits come from llama.cpp's preprocessing and are matched against it in Q6. The encoder is the same family as Inkling's (`qwen3vl_merger` against Inkling's own projector), so most of `vision/` carries over.
- First implementation on the CPU in FP32, held to llama.cpp's CPU encoder by the same cosine criterion as main 5.9.
- Coding agents send screenshots, which are larger than the photo used for Inkling's timings, and CPU encoding time grows with the square of the token count. The server caps image size per request (configurable). A GPU port is decided after measuring a 1920×1080 screenshot **[decision pending measurement]**; the VRAM for it would come from experts.
- Encodings are cached by image hash, as today.

---

## 11. Server and interface changes

| Area | Change |
|---|---|
| Config | `model` profile (section 4); per-profile engine arguments replace the Inkling-specific `llm_engine_args` |
| Settings | Stored per model profile. Options offered (context mode, KV precision, drafter) come from `hello` |
| Chat turn | Uses the engine's structured events when the engine reports `structured_output`; the server-side parser is removed once Inkling's format has moved to the engine (Q6) |
| API | `/v1/chat/completions`, `/v1/models` (9.3). `GET /api/system` returns the model block, capabilities and a ready-made VS Code model entry |
| Data model | Migration: runs and messages record `model_id`; settings keyed by profile; run source |
| Analytics | Expert grids sized from `layout`. Loop views (routing stability across passes, loop convergence) are shown only for models that report a loop. New for Qwen4: tier hits per token (VRAM, CPU), QSA selection statistics |
| Prompts and evaluation | Prompt versions and evaluation sets are per model profile; Doli's persona applies to the web interface under either model |
| Contracts | `ipc.md`, `telemetry.md`, `openapi.yaml` and `sse.md` get additive revisions; the telemetry frame gets a new version (section 12) |

---

## 12. Telemetry

Frame version 1 is laid out for Inkling: 48 layer visits, loop passes, 8 global-attention visits of 24 heads. Qwen4 has 40 visits, no loop and 10 QSA layers of 16 heads. Expert ids still fit in a byte (256 experts).

**Frame version 2**, same 2,000-byte size so rings and trace files keep their geometry:

- A model tag in the header; `frame_size` and the ring layout unchanged.
- Tier A: routed experts and gates for 40 visits, router entropy, stage times (Titan V segment, 3080 Ti segment, head, sampling, CPU expert time), one hop time, **cold-expert count per visit**, MTP counters.
- Tier A also carries, per QSA layer, the **rows read from host RAM** (`1m` mode).
- Tier B: residual norms, QSA attention entropy (10 × 16), **QSA selection statistics** (share of selected blocks in the most recent 4K, 32K, 256K and beyond), cache rows in VRAM and in host RAM.
- The trace file's metadata names the model; readers select the layout by frame version.

The overhead target stays ≤ 1% of decode throughput, verified by the same A/B benchmark.

---

## 13. Targets

Absolute numbers are set after the Q0 baselines, as in main 11. The estimates show what the arithmetic supports.

| Metric | Target |
|---|---|
| Decode at 256k mode | Floor: the best tuned llama.cpp result on these two cards with the same file, measured in Q0: **47.3 tok/s at 256K depth** (llama.cpp b13415; 77.4 at 32K, 92.9 at empty with the whole model in VRAM; `docs/reports/q0-foundation.md`). Expectation **[estimate]**: 70–90 tok/s without the drafter. Basis: about 2.0 GB of weights read per token against Inkling's 3.4 GB at 13.1 ms, plus 3–6 ms for cold experts |
| Decode slowdown with fill | ≤ 1.5 ms per token from empty to 256K **[estimate]** (indexer scan and block selection only) |
| Decode at 1M fill, `1m` mode | ≤ 6 ms per token slower than empty **[estimate]** (indexer over 1M, plus host reads), which is roughly 50–60 tok/s if the 256K expectation holds. Below the roll-out point: within noise of `256k` mode |
| Prefill | ≥ 1,200 tok/s at any fill up to 256K **[estimate]**; a cold 256K prompt in under 4 minutes. llama.cpp in Q0: 2,941 tok/s cold at 4K, 1,686 at 32K depth, 902 at 128K, 466 at 256K |
| Prefill beyond 256K, `1m` mode | Reported, not targeted. Expectation **[estimate]**: a cold 1M prompt takes 15–30 minutes, so the mode is meant for contexts that grow over a session or resume from a snapshot, not for cold loads |
| Time to first token, warm | New tokens only; a diverged prompt resumes from a snapshot; a parked session resumes in under 0.5 s plus new tokens |
| Speculative decoding | Measured net speed-up > 1.0, or reported for disabling |
| Telemetry overhead | ≤ 1% |
| Numerical agreement | Against llama.cpp: the layer-by-layer check (below). Between Doli's own backends (CUDA against the CPU reference, 14 Q2): the main 5.9 bands, in `64k` mode with FP16 KV. NVFP4 KV is judged against the FP16 run on the evaluation set |
| 256K function | A passkey placed near 250K is retrieved |
| 1M function | Passkeys placed near 10K, 500K and 1M of a 1M-token context are all retrieved; the first one checks that old blocks survive roll-out |
| Host-side KV exactness | With the VRAM row budget reduced, output is bit-identical to the all-VRAM run |
| Hardware configurations | Section 17.6: each configuration passes the numerical criterion and the function tests for both models; decode and prefill reported for each, with the single-card and CPU floors set from llama.cpp on the same hardware |
| Inkling regression | All existing tests pass; `doli-bench` within run-to-run noise of the Phase 1 gate |
| Agent end-to-end | A scripted VS Code agent session (read, edit, run a command, attach a screenshot) completes against `/v1/chat/completions`, under Inkling and under Qwen4 |
| Prefix reuse with VS Code | Reported: share of prompt tokens reused per turn over a recorded agent session |

---

## 14. Milestones

Working rules as in `doli_plan.md` section 0: one phase branch, milestone tags, labelled tests, a report per milestone, results appended to `bench/history.csv`.

| Milestone | Scope | Exit criteria |
|---|---|---|
| **V0 VS Code endpoint for Inkling** **[done 2026-12-24]** | Independent of Qwen4 and can ship first: `/v1/chat/completions` and `/v1/models` on the existing server, using the server's current Inkling parser and tool-call grammar; keep-alive; the VS Code model entry | Agent end-to-end criterion under Inkling; prefix-reuse report; VS Code timeout and reasoning-field **[verify]** items resolved. **[decision 2026-12-24, Q7 decision 1]** V0 comes last, after Q7: it builds on the structured events (the server parser is gone) and the agent end-to-end criterion runs under both models, the `1m` mode for agent clients (Q4 decision). `docs/reports/v0-openai-endpoint.md`, contract `docs/contracts/openai.md`: a scripted agent (`bench/agent/agent_replay.py`) passes under both models, reuse 92–99.9% after the first request, keep-alive verified; the real VS Code session under Qwen4 (driven by the user) fixed the scratch task with 96–99.9% reuse between tool rounds, no timeout (57 s first token, a 443 s xhigh answer), reasoning shown from `reasoning_content`, `editTools` `find-replace` |
| **H0 Inkling on one card and on the CPU** | Independent of Qwen4, and the first thing other people can run: CPU-executed experts (T3) for Inkling's single-card path, the fast CPU session for Inkling, start-up selection of the configuration | Section 17.6 criteria for Inkling on the Titan V alone, the 3080 Ti alone and the CPU alone |
| **Q0 Foundation** | Fetch files; `doli-inventory`; pin a llama.cpp build that runs Qwen4 as the oracle; tuned llama.cpp baseline on both cards (decode at empty, 32K, 128K, 256K; prefill); expert-usage capture on the evaluation prompts; lift the session interfaces (5.1) | Every **[verify]** in sections 3, 8.4, 9.2 and 10 resolved; Inkling regression criterion met after the refactor |
| **Q1 CPU reference** | Tokenizer, chat render, full `qwen4` graph on AVX-512 (GDN, QSA with indexer, n-gram path, MoE), FP16 KV | Tokenizer and chat render identical to the oracle; the layer-by-layer check below passes on the prompt set *(was: logits within the main 5.9 criterion, which llama.cpp misses against itself on Qwen4)* |
| **Q2 CUDA kernels** | Section 5.2 on sm_86, then sm_70; a reduced configuration on each card alone, with experts spilled through the existing T2 path | Each kernel matches the CPU; end-to-end on each card matches the CPU reference |
| **Q3 Dual GPU and placement** | Per-expert planner, T3 CPU path, NVFP4 KV, the `64k` and `256k` modes, the `1m` mode with rolling host-side rows, calibration, usage table | 256K and 1M functional; decode ≥ Q0 baseline at 256K; NVFP4 A/B reported; host-side KV exactness; selection statistics reported; spill verified under reduced budgets |
| **Q4 Performance** | Chunkwise GDN prefill, chunked QSA, cold-expert prefill policy, staged host selections for `1m` prefill, promotion policy, decode fusion, thread pinning | Section 13 decode and prefill criteria measured back to back against Q3 and the oracle, in both `256k` and `1m` modes; default-mode decision |
| **H1 Qwen4 on one card and on the CPU** | Section 17: the fast CPU session for Qwen4, the single-card plan for each card, start-up selection | Section 17.6 criteria for Qwen4 on the Titan V alone, the 3080 Ti alone and the CPU alone. **[done 2026-12-18]** `docs/reports/h1-qwen4-one-card-and-cpu.md`; decided 2026-12-18: one-card gate as dual (bands on lossless formats, KL/NLL for `256k`/`1m`), prefill parity accepted, no `1m` on the CPU, test labels in Q7 |
| **Q5 Sessions and MTP** **[done 2026-12-18]** | Snapshots and rewind, parked sessions, MTP drafter with verify-without-commit | Rewind and parking tests exact against a fresh prefill within the stated tolerance; speculative output identical to plain decoding |
| **Q6 Vision, chat module, IPC, telemetry** **[done 2026-12-18]** | Qwen4 vision; engine chat module and structured events; capabilities in `hello`; frame version 2; soak | Additive contract revisions written; 1-hour soak over IPC with no leak. `docs/reports/q6-vision-chat-ipc-telemetry.md`; vision agreement with llama.cpp gated on the position scheme (grid vs sequential), bands reported as in Q1; decided 2026-12-24: image cap 2,116, GPU vision encoder in Q7 (16 encode threads meanwhile), no CPU telemetry |
| **Q7 Server and interface** **[done 2026-12-24]** | Model profiles, per-model settings, the V0 endpoint moved onto structured events and served for Qwen4, analytics adaptation, migration | Agent end-to-end criterion under both models; web interface works under both models. `docs/reports/q7-server-and-interface.md`; decided 2026-12-24: the VS Code agent session moves to V0 (Q7 gates on Doli's own agent loop and the web interface under both models), one sampler per model, Qwen4 `max_tokens` 16,384, analytics filtered by the served model, drafter on by default in every GPU configuration, vision weights streamed |
| **U0 Interface and deployment** **[done 2026-12-24]** | After V0: agent sessions in runs (`session_of`, `round`, reasoning tokens), the agents'-mode notes, recorded Qwen4 fixtures, typed schemas (openapi 1.2.0); on-demand model fetching (`deploy/fetch-models.sh`, `deploy/gguf-merge.py`) and both models in the install check | Web interface against the real server under Qwen4 in `1m` after an agent session; install check passes in a fresh container for both models. `docs/reports/u0-qwen4-interface-and-deployment.md`. Left for when the GPUs can stand idle: the 8-hour soak (`web/soak/run.sh`, to gain Qwen4 and `/v1` turns) |
| **Gate** | Reports, bench, open-issue list | All of section 13 |

**Agreement with llama.cpp [decision 2026-12-17, Q1 report decision 1]:** Qwen4's logits are too sensitive for main 5.9's per-step bands against llama.cpp. Its CPU backend rounds matmul activations to 8 bits; 40 layers and top-8-of-256 routing amplify that until llama.cpp's own CPU and GPU runs differ by 1.56 nats (likely) and 3.37 (plausible), with decisive flips. The criterion against llama.cpp is therefore the **layer-by-layer check** (`bench/oracle/layer_check.sh`): the CPU reference rounds activations as llama.cpp's CPU backend does (`DOLI_QWEN4_GGML_ROUNDING`), each layer reads llama.cpp's residual from the layer below (`doli-validate --dump-inject`), and the median relative error of each layer's update must stay ≤ 2% (Q1: worst 1.06%). Per-case logit bands against the `-dev none` capture (`eval/oracle/llamacpp-b13415-qwen4-cpu`, the default oracle) are reported, not gated.

**Order [decision 2026-12-17]:** H0 first, then the Q series (Q0–Q7, with H1 between Q4 and Q5), then V0 last. Work happens on the branch `engine-build/qwen4`. Consequences:

- V0 comes after Q6 and Q7, so the endpoint is built directly on the engine's structured events (9.2) and served for both models from the start; the interim version on the server's Inkling parser is not built.
- Each engine milestone that changes what the engine reports (configurations in H0 and H1, capabilities and modes in Q6) is followed by the matching server backend and web interface changes, collected in Q7, so the whole application follows the new workflow and not only the engine.

---

## 15. Risks and open decisions

### Risks

| Risk | Mitigation |
|---|---|
| Expert usage is flat, so the cold experts take close to the worst-case share of accesses | Q0 measured it: flat when ranked on prompt tokens, concentrated when ranked on generated tokens (a third of the uniform cold share at 70–80% resident), so the ranking uses generated tokens. Levers: run without the drafter (81% resident), NVFP4 cache already assumed, a smaller quant for the coldest experts only |
| CPU round trips cost more than estimated, or interfere with the CUDA driver threads | Calibrated cost table chooses T2 or T3 per layer; fixed pinned pool (7.4); graphs split only where needed |
| Chunkwise GDN and chunked QSA do not reach the prefill target on the Titan V | The cost table can move a layer to the 3080 Ti; snapshots and parking reduce how often cold prefill is paid |
| NVFP4 KV on cards without FP4 hardware is slow to encode, or its quantiser cannot be matched | 8-bit rows (2,800 MiB) as fallback, at the cost of about 1.3 GiB of resident experts |
| The oracle's Qwen4 support changes between llama.cpp builds | Pin one build in Q0 and record it in `deploy/models.md`, as for b12779 |
| Refactoring the session interfaces slows Inkling | The interface is virtual only at chunk granularity; regression criterion in Q0 |
| Screenshots are too slow on the CPU encoder | Image cap; GPU port decision after measurement (section 10) |
| VS Code removes the sign-in-free Local harness (announced for February 2027), or changes how own models are reached | The endpoint is plain Chat Completions, so any other agent that speaks it can replace VS Code without server changes. Track the Copilot-harness route (`chat.agentHost.byokModels.enabled`) and test it in V0 |
| VS Code rewrites its prompt prefix between turns, so little of it can be reused | Measured in V0. Snapshots at the end of the system prompt and tool list limit the loss to the conversation part |
| The Titan V alone, once it is the daily configuration, runs at well under half the dual-card rate | Stated in 17.4 so it is a known cost. Levers: the Titan V in the primary slot, the desktop on the integrated graphics, the drafter off, host-side KV |
| A future card needs a driver that no longer supports the Titan V | The two cannot share one driver; the build selects kernels per installed architecture and has a generic path for an unknown one (17.7) |
| An agent's parallel requests queue behind each other | Expected with one generation at a time; parked sessions remove the prefill cost, not the wait |
| Titan V margin (about 600 MiB) is consumed by larger measured sizes | Move one layer to the 3080 Ti; its experts then join the cold pool |
| `1m` mode: selections are scattered over the whole context, so most selected rows come from host RAM through the Titan V's slow link | Selection statistics measured in Q3 before tuning. Levers: the Titan V's margin goes to rows; move one QSA layer's cache duty by shifting the layer split; accept a lower rate beyond the roll-out point |
| `1m` mode: scattered small reads from mapped host memory fall far short of the link's bandwidth | Fall back to gathering the selected rows on the host and uploading them as one buffer per layer, at the cost of a round trip per QSA layer |
| A 1M test takes 15–30 minutes of prefill | Labelled as a bench test, run at milestone gates only; exactness is tested at small context with a reduced VRAM budget |

### Open decisions

1. ~~Which Q4_K_M build~~ Closed in Q0 [decision 2026-12-17]: ggml-org's Q4_K_M merged into one file (3.1); no split-file loading is needed.
2. Whether `1m` becomes the default mode (6.7).
3. Whether a second API format (Anthropic Messages or Responses) is added for VS Code, after V0 shows what Chat Completions loses.
4. ~~GPU vision port~~ Decided 2026-12-24 (Q6 report): port the encoder to CUDA in Q7 (section 10).
5. Whether VS Code runs should be attachable to a project for analytics filtering.
6. Number of parked sessions and snapshots, after measuring real agent sessions.

---

## 16. Carry-over to GLM-5.3-Flash

Not part of this work; listed so Qwen4 decisions do not close doors.

| Built for Qwen4 | Reused for GLM-5.3-Flash |
|---|---|
| Session interfaces, model profiles, capabilities, structured output, OpenAI-compatible endpoint | As is |
| Per-expert placement, usage table, T3 CPU experts | As is; a disk tier is added below T3 |
| Sparse attention with an indexer selecting 2,048 tokens | Same idea with latent (MLA) rows |
| Linear-attention state, chunkwise prefill, snapshots, parked sessions | Same pattern with the model's own linear-attention variant |
| Q4_K and Q6_K kernels | As is |
| 256K target mode | Same target **[decision 2026-12-11]** |
| Rolling host-side rows (`1m` mode) | Available if a longer mode is wanted there; its cache is latent rows of similar size per token |

---

## 17. Hardware configurations

**[decision 2026-12-17]** No code path may assume two cards. Both models run in every configuration below, and each is implemented, tested and measured.

### 17.1 Configurations

| | Configuration | Status |
|---|---|---|
| A | 3080 Ti + Titan V | Today's machine. Sections 6 and 13 |
| B | Titan V alone | The daily configuration after the 3080 Ti leaves, until a GPU upgrade |
| C | 3080 Ti alone | For completeness, and for the card's next machine |
| D | CPU alone | Fallback when no usable GPU is present, the baseline every other configuration is checked against, and the way to try the project on other machines (17.8) |
| E | A future card | Not built here; 17.7 keeps the door open |

The configuration is chosen at start-up: `--devices auto` (default) uses what the planner finds; `cpu`, `0`, `1` or `0,1` forces one. `hello` reports it, and the server and the VS Code model entry adapt (context window, drafter availability).

### 17.2 One design for all of them

- **A plan is a list of segments.** Each segment is a run of layers bound to one backend: a CUDA device or the CPU. Configuration A has two GPU segments, B and C one, D one CPU segment. Hand-offs exist only between segments.
- **Experts have their own placement.** Whatever the segment, each expert is in that device's VRAM or in host RAM, run by the CPU during decode (T3, section 6.3). On one card most experts are in host RAM; on the CPU all weights are.
- **The CPU expert kernels are shared.** The fast AVX-512 expert path built for T3 is the same code the CPU-only session uses for its MoE layers.
- **Two CPU paths, kept apart.** The existing CPU reference stays simple and is the numerical oracle. The fast CPU session is new: pinned thread pool, quantised mat-vec and GEMM for prefill, and CPU versions of each model's attention (Inkling's global and sliding-window attention; Qwen4's GDN, indexer and sparse attention). It is tested against the reference. **[H1]** Qwen4's fast session keeps the reference's arithmetic, so its logits are bit-identical to the reference; its speed comes from blocking and threading, and it runs f32 experts (`qwen4::FastCpuSession`).
- **Inkling's single-card path exists already** (M1.2 runs the full model on each card alone with experts in pinned host RAM, read across PCIe). It gains the T3 path here, which the per-token arithmetic favours on a slow link.
- **Caches follow the same rules everywhere.** On one card the attention caches stay in VRAM while they fit and roll to host RAM as in `1m` mode (6.4); on the CPU they are simply in host RAM.

### 17.3 Setting up the Titan V as the only card

Two changes are worth making when the 3080 Ti leaves **[verify]** on this board:

- **Primary slot.** The Titan V is on a Gen 3 x4 link today because it sits in the second slot. In the primary slot it should get Gen 3 x16, about four times the host-to-device rate, which matters for streaming cold experts during prefill.
- **Desktop on the integrated graphics [decision 2026-12-17].** The board has an output for the 9950X's integrated graphics. Driving the displays from it keeps about 1 GiB of the Titan V free, at the price of about 2 GB of system RAM reserved for the integrated graphics (the reserved size is usually a firmware setting **[verify]**). The trade is worth it on one card: VRAM is the scarce resource there, 1 GiB holds about 550 more experts, and host RAM use stays near 50 GiB of the remaining 62 even in `1m` mode with the parking budget full. The figures below assume this.

The other project's bge-m3 stays on the Titan V as today.

### 17.4 Qwen4 budgets and expectations

VRAM, `256k` mode, drafter off **[estimate]**:

| MiB | Titan V alone | 3080 Ti alone |
|---|---|---|
| Budget after reserve | 9,816 | 10,428 |
| Base weights, all 40 layers | 1,400 | 1,400 |
| LM head | 400 | 400 |
| QSA caches, NVFP4, 256K | 1,520 | 1,520 |
| GDN state and scratch | 637 | 637 |
| Routed experts in VRAM | 5,859 of 18,596 (32%) | 6,471 (35%) |

With about two thirds of the expert bytes in host RAM, the CPU carries most expert evaluations, and decode speed depends on how skewed expert usage is. The drafter is off by default on one card: its 1.2 GiB would take the resident share to about 25%. Host RAM holds the whole 33 GiB file in configuration D and about 26 GiB of it in B and C, which fits beside the aux engine and the server.

| Qwen4 **[estimate]** | Decode | Prefill | Default mode |
|---|---|---|---|
| A, both cards | 70–90 tok/s | ≥ 1,200 tok/s | `256k` |
| C, 3080 Ti alone | 30–50 tok/s | Limited by streaming about 12 GiB of cold experts per chunk; several hundred tok/s | `256k` |
| B, Titan V alone | 25–40 tok/s | As C, and much lower if the card stays on the x4 link | `256k` |
| D, CPU alone | 10–18 tok/s | 50–90 tok/s | `64k` |

**Measured in H1** (H1 report; `256k` on one card, `64k` on the CPU; decode on real text, synthetic ids in brackets):

| Qwen4, measured | Decode, empty / at the mode's fill | Prefill, 4,096 tokens | llama.cpp holding the same context |
|---|---|---|---|
| C, 3080 Ti alone | 68.4 / 65.2 (65.2 / 64.4) tok/s | 847 tok/s | 62.8 / 52.9, 808 |
| B, Titan V alone | 56.5 / 52.8 (50.5–53.8 / 48.9–50.2) tok/s | 484–520 tok/s | 48.1 / 31.4, 485 |
| D, CPU alone | 17.0 / 16.1 (18.0 / 16.8) tok/s | 215 tok/s | 16.9 / 14.8, 212–216 |

The resident share is lower than the estimate above: 2,620 experts (26%) on the 3080 Ti and 2,279 (22%) on the Titan V, because the non-expert weights take 2,582 MiB and the `256k` session about 3.5 GiB (caches and scratch). On real text 34–37% of decode evaluations are served from VRAM. Weights read per decoded token are 3.27 GB, not 2.0.

Basis: about 2.0 GB of weights read per token; dual-channel DDR5-6000 delivers roughly 60 GB/s in practice, which bounds CPU-only decode near 30 tok/s before compute and attention costs; prefill on the CPU is compute-bound at about 6.6 GFLOP per token. On the CPU a cold 256K prompt would take over an hour, so `64k` is the default there; `256k` remains available. **[decision 2026-12-18, H1]** `1m` is not offered on the CPU (23 GiB of FP16 caches); an agent profile falls back to `256k` there (measured: a 256K prompt takes about 23 minutes).

### 17.5 Inkling expectations

| Inkling 2 Mini | Decode | Prefill | Notes |
|---|---|---|---|
| A, both cards | 72–76 tok/s empty, 60 at 65K (measured, Phase 1 gate) | 1,781–2,306 tok/s (measured) | Unchanged |
| B or C, one card | 15–25 tok/s **[estimate]** with CPU-executed experts | Reported | The M1.2 report has the measured figure for the existing PCIe path |
| D, CPU alone | 6–12 tok/s **[estimate]** | 30–55 tok/s **[estimate]** | Three loop passes per token read about 3.4 GB of weights |

Inkling reads more weight bytes per token than Qwen4, so it loses more on one card and on the CPU. Its global attention also grows with context, which the CPU pays in full.

### 17.6 Evaluation

For each of A, B, C and D, and for each model:

- **Numerical:** the main 5.9 criterion against the CPU reference and the llama.cpp oracle. Configurations are not expected to be bit-identical to each other; each must pass the criterion.
- **Function:** tool-call grammar, vision, prefix reuse and rewind, the long-context passkey for the configuration's default mode, and the VS Code agent session.
- **Speed:** `doli-bench` decode at empty and at the default mode's fill, and prefill, appended to `bench/history.csv` with the configuration recorded. Floors for B, C and D are the best tuned llama.cpp result on the same hardware and file.
- **Placement:** the plan and the share of expert evaluations served from VRAM and from the CPU, from telemetry.
- **How it is run:** B and C by hiding the other card from the process, D by `--devices cpu`, so all four can be measured on today's machine before the 3080 Ti leaves. Tests carry the labels `cpu`, `gpu1` and `gpu2`. **[done Q7]** Added next to the existing labels, with `ctest` presets of the same names.

### 17.7 Later cards

- The driver branch and CUDA version are pinned for the Titan V. A newer card will need a newer driver and toolkit that no longer support Volta, so the two cannot run in one machine under one driver **[verify]** when the time comes.
- Kernels are built per installed architecture (today sm_70 and sm_86), selected at start-up. An architecture the build does not know gets the generic FP16 tensor-core path, so a new card works before it is tuned.
- Tuning for a new card (native low-precision formats, larger VRAM, a different link) is a later milestone, started from `doli-calibrate` on that card.
- A CUDA 13 build for newer NVIDIA architectures is the one kind of outside port that may be merged (17.8). It would be a separate build from the Titan V's CUDA 12.8 one, since CUDA 13 does not support Volta **[verify]**.

### 17.8 Running on other people's machines

The engine was built around one machine, and that has kept others from trying it; one fork is already porting the engine to an AMD Radeon RX 7900 XTX. The CPU runtime is the supported way in. Ports to other GPUs are left to the people who want them.

- **A build without CUDA.** A CMake option builds the engine, the tools and the server with no CUDA toolkit installed. `--devices cpu` is then the only configuration, and GPU tests are skipped by label.
- **CPU baseline: AVX-512 is mandatory [decision 2026-12-17].** There is no AVX2 path; the people interested run Ryzen 7000 and 9000 processors. The required instruction subsets are those both generations share (Zen 4's set, which includes VNNI, VBMI and BF16); nothing may depend on an extension only Zen 5 has **[verify]** against what the kernels use. On a CPU without them the engine exits at start-up with a message naming what is missing. Ryzen 7000 executes 512-bit operations as two 256-bit halves, so it runs the same kernels more slowly than the 9950X the figures in 17.4 and 17.5 assume.
- **Stated requirements.** RAM needed per model and mode is printed by `doli-info` and documented: roughly 20 GB for Inkling and 40 GB for Qwen4 at `64k` **[estimate]**.
- **No machine-specific assumptions in the CPU path:** thread count and pinning come from the detected topology, model paths from configuration, and nothing reads this machine's calibration files.
- **Ports [decision 2026-12-17].** No effort goes into making ports easier, and no backend interface is designed for them. Ports to non-CUDA GPUs, including the Radeon one, are not merged; their authors maintain them in their forks. The only ports that may be considered for merging are CUDA 13 ones for newer NVIDIA architectures (Hopper, Blackwell).
- **Not promised:** performance on hardware other than this machine. The numerical tests against the CPU reference are what a fork can use to check itself.

---

## 18. References

- vLLM, "Qwen4-35B-A3B on vLLM: Day-0 Support": https://vllm.ai/blog/2026-12-04-qwen4-35b-a3b
- Qwen4 35B-A3B architecture summary: https://sebastianraschka.com/llm-architecture-gallery/models/qwen4-35b-a3b/
- GGUF configuration, sizes and cache arithmetic: https://ginigen-ai-edge-ai-news.static.hf.space/a/qwen4-35b-a3b-gguf-20-kib-per-token-cache-20b-ngram-table-2026-12-04.html
- File sizes for the MTP and mmproj GGUFs: https://lilting.ch/en/articles/qwen4-35b-a3b-evo-x2-m1max-test
- VS Code, "Add model providers and local models": https://code.visualstudio.com/docs/agent-customization/model-providers
- Doli measurements: `docs/reports/phase1-bench.md`, `m1.3-dual-gpu.md`, `m1.5-performance.md`; contracts in `docs/contracts/`