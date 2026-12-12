# Doli: Local LLM Suite — Plan and Specification

Version 0.3 · 2026-11-26 · Status: planning baseline; memory and two-card behaviour measured

Doli is a fully local assistant suite: a purpose-built inference engine for Inkling 2 Mini on a dual-GPU workstation, a C++ backend with project-scoped retrieval, and a web interface for chat, document library, management and live model analytics. No cloud LLM is used. The only outbound call is optional web search.

Conventions used in this document:

- **[verify]** marks a fact taken from public model documentation that must be confirmed against the actual files in Phase 0/1.
- **[estimate]** marks a number derived by calculation, not measurement.
- **[decision]** marks a choice made here that can be revisited.

---

## 1. Goals and non-goals

### Goals

1. Run Inkling 2 Mini (Q4_K_M GGUF, about 17 GB) across a 3080 Ti and a Titan V with the highest achievable tokens per second at 64K context, and a 128K mode on demand.
2. Use both GPUs and system RAM deliberately: static placement by cost, dynamic spill only when a budget is exceeded.
3. Expose internal model behaviour (expert routing, loop behaviour, per-stage timing, memory tiers) continuously, with a measured overhead of at most 1% of decode throughput.
4. Provide project-scoped retrieval over Markdown/MDX with a hybrid flow: retrieve first, then let the assistant search and read inside known documents.
5. Serve everything through a production-grade C++ API (Drogon) and a React/TypeScript interface with WebGL analytics.
6. Present a single assistant persona, **Doli**, for day-to-day tasks and data analysis using project documents and web search.

### Non-goals

- Multi-user serving, concurrency, authentication, remote access.
- PDF, OCR, Office formats.
- Model fallback to other architectures. The engine targets `inkling2_loop` only, plus the two small Qwen3 CPU models.
- Fine-tuning or training.

---

## 2. Platform baseline

| Item | Value |
|---|---|
| OS | Ubuntu 24.04 LTS only |
| CPU | Ryzen 5 9600X, 6 cores / 12 threads, AVX-512 |
| RAM | 64 GB DDR5-6000 |
| GPU 0 | RTX 3080 Ti (Ampere, GA102, sm_86), 12 GB, PCIe Gen 4 x8 |
| GPU 1 | Titan V (Volta, sm_70), 12 GB, PCIe Gen 3 x4 |
| NVIDIA driver | Branch 580 (last branch supporting Volta) |
| CUDA Toolkit | 12.8 (12.8.61 installed; pinned in `deploy/toolchain.md`) |
| Compiler | GCC 13+, C++20, CMake 3.28+ |
| Database | PostgreSQL 16+ with pgvector |

The driver and toolkit are pinned for the life of the Titan V in this machine. Every CUDA translation unit is built for both `sm_70` and `sm_86`.

### 2.1 VRAM reservations outside Doli

Before the move: 2.5 GB used on the 3080 Ti (two displays plus a bge-m3 instance from another project), 0.2 GB on the Titan V. Measured free memory in that state (llama.cpp, 2026-11-26): 9,620 MiB on the 3080 Ti, 11,732 MiB on the Titan V.

After the move (nvidia-smi, 2026-12-02): 737 MiB used and 11,175 MiB free on the 3080 Ti (displays only); 1,526 MiB used and 10,525 MiB free on the Titan V (the bge-m3 embedder, 1,516 MiB).

**[decision]** Based on the measurements in section 5.4:

1. Displays stay on the 3080 Ti.
2. The other project's bge-m3 (1.5 GB) moves to the Titan V. Done 2026-12-02.

The placement planner (section 5.5) takes a per-device `reserved_mb` value and measured free memory at start-up, so this is a configuration change, not a code change.

---

## 3. Model facts: Inkling 2 Mini

| Property | Value |
|---|---|
| Architecture id | `inkling2_loop` |
| Parameters | 26.4B total, 3.4B active per pass, 5.4B weight activations per token |
| Stored layers | 24 |
| Loop | Layers 6–17 run 3 times per token → 48 layer evaluations |
| MoE | 128 experts per layer, 8 routed per token |
| Hidden size | 2304 |
| Attention | 24 query heads, 8 KV heads, head dim 128 (GQA 3:1) |
| Local attention | 20 of 24 layers, sliding window 1,024 tokens |
| Global attention | 4 layers: 5, 11, 17, 23 (verified: `attention.sliding_window_pattern`) |
| Per-pass state | Each loop pass keeps its own KV cache and convolution cache |
| Other components | Short convolution (kernel 4), relative attention bias (`d_rel` 16, extent 1,024), loop controller (gate rank 64), final logit soft-capping 30.0 (all verified, see 3.1) |
| Drafter | 3-layer block drafter (block size 8), shipped as a separate DSpark GGUF (`dflash` architecture, 54 tensors). It uses the main model's embedding and LM head and reads hidden states from the looped layers. See `deploy/models.md` |
| Vision | 23-layer ViT, width 1024, 20×20 px patches, 2×2 merge, MLP projector to 2304. Shipped as a separate `mmproj-F16.gguf` (610 MiB). See `deploy/models.md` |
| Vocabulary | 201,024 embedding rows; 200,058 tokenizer entries |
| Reasoning control | `reasoning_effort`: none, minimal, low, medium, high, xhigh, max, or 0.0–0.99 |
| Licence | Apache 2.0 |

Reference implementations for correctness: llama.cpp (GGUF, `inkling2_loop`) and Hugging Face Transformers (`Inkling2Loop*`).

### 3.1 Facts from the GGUF file (M1.0, 2026-11-27)

Source: `doli-inventory` on `Inkling-2-Mini-UD-Q4_K_M.gguf` (GGUF v3, 59 metadata keys, 744 tensors, 16,598,564,864 bytes of tensor data). Full inventory: `docs/inventory/Inkling-2-Mini-UD-Q4_K_M.json`; cross-checked tensor by tensor against llama.cpp's `gguf-py` reader.

| Item | Value |
|---|---|
| Loop | `loop.start` 6, `loop.end` 18 (exclusive), `loop.count` 3, `loop.varying` false |
| Positional encoding | None (`rope.dimension_count` 0); relative attention bias only |
| Attention extras | Q/K/V short convolutions, output gate (`attn_gate`), attention sinks (`attn_sink_proj`), per-head Q clip (`qk_clip` 22.63) and relative-bias clip (8.0), log-length scaling (`log_scale_floor` 8192, `log_scale_alpha` 0.1) |
| Global-layer extras | Layers 5/11/17/23 add Q/K/V input norms, K/V convolution projections and a 3-way `attn_res_query` |
| Attention residual | `attn_res.block_size` 6; per-layer `attn_res_query` / `ffn_res_query` vectors read earlier block outputs (the hop-payload question in 5.3) |
| Activation | SiTU (`situ_beta` 4.0, `situ_linear_beta` 25.0); expert weights scale 8.0; router bias `exp_probs_b` |
| Expert FFN | Fused `ffn_gate_up_exps` [2304 → 2×1152] and `ffn_down_exps` [1152 → 2304], 128 experts, plus a per-expert F32 scale for each |
| Loop controller | Core layers 6–17 carry `loop_{q,k,v,ffn}_ctrl_{down,gain,forget}` and `loop_msg_query` (108 MiB in total, F32) |
| Embedding / LM head | Separate tensors, both Q8_0, 469.3 MiB each (not tied) |
| Tokenizer | GPT-2 style BPE, pre-tokenizer `inkling2`, 424,413 merges; EOS/EOT 200006, padding 199999, no BOS |
| Chat template | Reasoning effort becomes a system line (`Thinking effort level: <n>`, default 0.9). No generation prompt: the model emits its own `<|message_model|>` header. Tool calls are `<|message_model|>{name}<|content_invoke_tool_json|>{"name":…,"args":…}` |
| Sampling defaults in file | temperature 1.0, top-k 0, top-p 1.0, min-p 0.0 |

Storage types (this decides the kernel set in 5.2):

| Type | Tensors | MiB | Used for |
|---|---|---|---|
| NVFP4 | 40 | 10,935.0 | Expert gate/up and down, layers 0–19 |
| Q5_K | 4 | 1,782.0 | Expert gate/up, layers 20–23 |
| Q8_0 | 150 | 2,968.3 | Attention projections, expert down for layers 20–23, embedding, LM head |
| F32 | 518 | 140.7 | Norms, router, convolutions, loop controller, scales |
| BF16 | 32 | 3.7 | Attention sink and K/V convolution projections |

The file name says Q4_K_M, but it contains no Q4_K tensors. The experts are NVFP4: 64-value blocks with four E4M3 scales and packed E2M1 values (36 bytes per block), plus a per-expert F32 scale. Neither the 3080 Ti nor the Titan V has FP4 hardware, so NVFP4 is decoded in software on both cards.

Not in this file: the drafter and the vision tower. Both come as separate files from the same repo (`unsloth/Inkling-2-Mini-GGUF`), in the mainline layout that matches this file. `deploy/models.md` lists which file each milestone needs and how to fetch it.

### 3.2 KV cache arithmetic

- One global-layer evaluation stores K and V for 8 heads × 128 dims = 2,048 values per token.
- Global evaluations per token: layer 5 (×1), 11 (×3), 17 (×3), 23 (×1) = 8.
- Local evaluations: 40, each capped at 1,024 positions. The engine's rings hold 1,024 + ubatch rows, because a chunk stores its keys before attending (M1.2).

| Context | Global KV, FP16 | Global KV, 8-bit | Local KV, FP16 |
|---|---|---|---|
| 64K | 2.15 GB | 1.07 GB | 0.17 GB |
| 128K | 4.29 GB | 2.15 GB | 0.17 GB |

Six of the eight global caches belong to the loop core.

The global-layer set is confirmed by the GGUF metadata (3.1), so these figures stand. `doli-inventory` derives the same numbers from the file: 1,088 MiB of global KV at 64K in q8_0 (32 values in 34 bytes), matching the llama.cpp measurement below.

**Measured with llama.cpp build 12779 at 64K, 8-bit KV:** global KV 1,088 MiB (1,024 MiB plus 6.25% format overhead, confirming eight global caches); local KV 382 MiB (llama.cpp allocates 4,608 slots per local cache); convolution state 15 MiB.

---

## 4. System architecture

Three processes, one codebase for the engine:

```
Browser (React/TS, WebGL)
        │  HTTP + SSE (localhost only)
        ▼
doli-server            Drogon: API, queue, agent loop, RAG orchestration
   │        │
   │        └── PostgreSQL + pgvector (Unix socket)
   │
   ├── doli-engine --role=llm     GPU 0 + GPU 1 + RAM spill: Inkling 2 Mini
   └── doli-engine --role=aux     CPU: Qwen3-Embedding-0.6B, Qwen3-Reranker-0.6B
```

- **Process isolation:** a GPU fault restarts `doli-engine` without taking down the API or losing chat state.
- **IPC:** Unix domain sockets with a length-prefixed binary protocol for requests and token streams. Telemetry travels through a shared-memory single-producer ring so the engine never blocks on a reader.
- **Supervision:** `doli-server` starts, health-checks and restarts both engine roles. systemd units for server and PostgreSQL.
- **Network exposure:** bind to `127.0.0.1` only. No auth.

---

## 5. Inference engine

### 5.1 Module map

| Module | Responsibility |
|---|---|
| `gguf` | mmap loader, tensor directory, metadata, quant type decode tables |
| `tokenizer` | BPE tokenizer and chat template from GGUF metadata; image placeholder handling |
| `tensor` | Typed views, device tags, pinned host allocations |
| `backend/cpu` | AVX-512 reference backend: full model, used for validation, CPU models and spill |
| `backend/cuda` | Kernels built for sm_70 and sm_86, stream and event management |
| `graph/inkling2_loop` | Layer definitions, loop schedule, MoE routing, attention variants |
| `graph/qwen3` | Dense graph for embedding and reranker (aux role) |
| `placement` | Device budgets, static plan, spill tiers |
| `kv` | Per-evaluation caches, ring buffers for local layers, 8-bit storage |
| `sampler` | Temperature, top-p, min-p, repetition controls, grammar/JSON constraint for tool calls. **[decision 2026-12-08]** The engine grammar checks JSON syntax and the declared tool name within the top-32 candidates; argument schemas are validated by `doli-server` (Phase 2) |
| `mtp` | Drafter execution and verification for speculative decoding |
| `vision` | ViT encoder and projector. **[decision 2026-12-08]** Runs on the CPU (FP32, F16 weights) for now; a GPU port is deferred. Images arrive as raw RGB over IPC |
| `telemetry` | GPU ring buffers, shared-memory export, replay capture |
| `ipc` | Socket protocol, request lifecycle, cancellation. Contract: `docs/contracts/ipc.md` (frozen M1.6) |

Shared between LLM and aux roles: `gguf`, `tensor`, `backend/cpu`, quantized matmul, normalisation, thread pool, `ipc`. Model graphs and tokenizers are separate.

### 5.2 Kernel strategy

**[decision]** Same level as llama.cpp's CUDA backend: hand-written CUDA kernels for the hot paths, vendor libraries only where they are already optimal.

| Kernel | Notes |
|---|---|
| Quantized mat-vec / mat-mul (NVFP4, Q5_K, Q8_0; BF16 and F32 for small tensors) | In-kernel dequantization; batch-1 decode path and batched prefill path are separate kernels. The type set comes from the GGUF inventory (3.1): NVFP4 covers 77% of the weight bytes, and neither card has FP4 hardware, so NVFP4 decodes through a lookup table into FP16 (both cards) or INT8 (sm_86 dot-product path) |
| MoE gather-and-apply | Router top-8, then 8 expert FFNs per token; batched prefill groups tokens by expert |
| Attention, local | Ring-buffer KV, window 1,024, relative bias |
| Attention, global | Long-context KV, 8-bit or FP16 storage, dequantize on read |
| Short convolution | Kernel 4 with per-pass cache |
| Norms, activations, residuals, soft-cap | Fused where adjacent |
| Float GEMM fallback | cuBLAS |

Per-architecture differences:

- **sm_86 (3080 Ti):** FP16 and BF16 tensor-core paths, INT8 dot-product paths available.
- **sm_70 (Titan V):** FP16 tensor-core path only; no BF16 or INT8 tensor-core acceleration. Kernels select at compile time.

### 5.3 Execution plan for one token

```
Titan V   : embed → layers 0–5
   hop 1  : hidden state (2304 values) → 3080 Ti
3080 Ti   : layers 6–17, pass 1 → pass 2 → pass 3
   hop 2  : hidden state → Titan V
Titan V   : layers 18–23 → final norm → LM head → (sampling)
```

- Two device hops per token. Measured on this machine: 22–30 µs per hop for payloads up to 36 KiB, so two hops cost under 0.1 ms per token.
- The hop payload is larger than one hidden state, because the model's attention-residual blocks read earlier block outputs. Measured (M1.3), in f32, sending only the blocks the receiving card lacks:
  - prefix → core: 18,432 bytes per token (the hidden state and one block);
  - core → suffix: 27,648 bytes per token (the hidden state and two blocks).
- The two cards have no peer-to-peer path; every hand-off is staged through host memory at about 2.5 GB/s (limited by the Titan V's Gen 3 x4 link).
- Prefill is where this matters: a 4,096-token chunk moves about 280 MiB per hand-off, roughly 110 ms. Prefill uses smaller chunks and overlaps the transfer with compute on the other card.

Rules for the per-token path, taken from the llama.cpp investigation (section 5.10):

1. No device-property, NVML or memory-info queries after initialisation. One `cudaGetDeviceProperties` call costs 0.8–1.9 ms on the 3080 Ti.
2. Every loop pass's KV cache and convolution state lives on the same card as that layer's weights. No KV data ever crosses between cards.
3. Each layer evaluation runs entirely on one card.
- **[decision]** Sampling runs on the Titan V with only the chosen token id and the top-k logprobs copied to host. **[decision 2026-12-08]** The sampler draws from the top 32 candidates (temperature, top-p, min-p applied within them); full-vocabulary sampling is not planned.

### 5.4 Device budget

Measured weight sizes for `Inkling-2-Mini-UD-Q4_K_M.gguf` (llama.cpp build 12779):

| Component | Size |
|---|---|
| All weights | 15,829 MiB |
| Expert tensors | 14,094 MiB: 546.8 MiB per layer for layers 0–19 (NVFP4), 789.8 MiB for layers 20–23 (Q5_K gate/up, Q8_0 down) |
| Attention, router, loop controller, norms | 797 MiB: 28.6 MiB per prefix/suffix layer, 37.7 MiB per core layer (loop controller adds 9 MiB) |
| Token embedding table | 469.3 MiB (Q8_0) |
| LM head | 469.3 MiB (Q8_0, separate from the embedding table) |

By placement group (from `doli-inventory`, M1.0): prefix layers 0–5 3,452.6 MiB, core 6–17 7,013.7 MiB, suffix 18–23 4,424.6 MiB. An earlier reading had the two 12-layer halves equal; the inventory shows the suffix is heavier because of the Q5_K/Q8_0 experts in layers 20–23.

Planned placement at 64K with 8-bit global KV. Weight and KV rows are from the GGUF inventory or derived from measured values. The vision and drafter rows are the sizes of the files named in `deploy/models.md`.

- **Local KV and convolution state** come from the engine's KV layout (M1.2). Each local ring holds `n_swa + ubatch` = 1,280 rows in FP16: a chunk stores its keys before attending. The earlier figures (80 / 30) assumed about 1,024 rows.
- **Scratch** is the target. M1.2 measured 177 MiB at ubatch 256.

| Item (MiB) | 3080 Ti | Titan V |
|---|---|---|
| Free before Doli (displays on 3080 Ti, bge-m3 on Titan V; measured 2026-12-02) | 11,175 | 10,525 |
| Layer weights | 7,014 (layers 6–17) | 7,877 (layers 0–5, 18–23) |
| LM head | — | 469 (not tied to the embedding table) |
| Embedding table | — | host RAM |
| Vision encoder (mmproj F16; on the CPU for now, see 5.1; reserved for a later GPU port) | 610 | — |
| Drafter (DSpark Q8_0, optional) | — | 481 |
| Global KV, 64K (128K) | 816 (1,632) | 272 (544) |
| Local KV + convolution state | 153 (30 local evaluations) | 51 (10) |
| Scratch target (measured 177) | 500 | 500 |
| **Total, 64K** | **about 9,095** | **about 9,650** |
| **Margin, 64K** | **about 2,080** | **about 875** (about 1,355 without the drafter) |
| **Margin, 128K** | **about 1,265** | **about 600** (about 1,085 without the drafter) |

The measured sizes move about 860 MiB of weight from the 3080 Ti side to the Titan V side compared with the earlier equal-halves estimate. The Titan V is now the tighter card. If its margin is too small at 128K, the levers in order are: run without the drafter at 128K (481 MiB), then move the LM head (469 MiB) to the 3080 Ti, which has room for it at both context sizes. The drafter must then follow the LM head.

Observations from the llama.cpp runs that constrain this design:

- llama.cpp assigns all expert tensors to one device (14,072 MiB), so it cannot place this model on two 12 GB cards without manual tensor overrides. Its automatic fit moves every expert to system RAM.
- llama.cpp's scratch buffers are 6.6 GB per device at the default batch and 1.8 GB at a 128-token micro-batch. The 500 MiB target above requires chunked prefill and no materialised copies of selected expert weights.
- With experts split manually across both cards, the full model loads at 64K with every tensor in VRAM, so the placement is feasible on this hardware.
- In that configuration llama.cpp generated at 2.5–2.75 tokens per second with GPU utilisation under 5% and one CPU thread saturated, with either KV precision. A CPU profile showed the thread polling the NVIDIA driver, with no compute functions.

Interop measurements (llama.cpp build 12779, 8K context, generation speed):

| Model and placement | Tokens/s | GPU utilisation |
|---|---|---|
| Inkling UD-Q2_K_XL, Titan V only | 35.0 | 96% |
| Inkling UD-Q2_K_XL, both cards, experts split per layer | 2.8 | 5–8% |
| Inkling UD-Q2_K_XL, both cards, `-ts 42,7` with suffix experts on Titan V | 8.8 | 17% / 5% |
| Qwen3.8-27B UD-Q4_K_M, both cards, 32K | 34.1 | 41% / 64% |

The cause was identified by a dedicated investigation; see section 5.10.

### 5.5 Placement planner

Inputs: tensor directory with exact sizes, context mode (32K / 64K / 128K), KV precision, per-device `reserved_mb`, measured free memory, a per-device cost table (seconds per layer evaluation, measured by a calibration run and cached).

Output: a static plan assigning every tensor and every cache to a tier.

| Tier | Location | Used for |
|---|---|---|
| T0 | 3080 Ti VRAM | Loop core weights, core KV |
| T1 | Titan V VRAM | Prefix and suffix weights, their KV, head |
| T2 | Pinned host RAM | Embedding table (optional), overflow KV blocks, cold expert weights |
| T3 | CPU execution | Layers or experts computed on CPU when T2 residency would cost more than CPU compute. Not implemented: no plan on this machine needs it (M1.3) |

Rules:

1. The loop core is never split across devices.
2. No dynamic movement during a token. Tier changes happen only between requests or at explicit context-mode switches.
3. The plan is logged and exposed to the dashboard.

### 5.6 Context modes and spill

| Mode | Use | KV precision | Expected spill |
|---|---|---|---|
| 32K | Quick chats | FP16 | None |
| 64K (default) | Reasoning, RAG | FP16 global, FP16 local; 8-bit global while the drafter is loaded | None |
| 128K (on demand) | Large document sessions | 8-bit global | None if budgets hold; otherwise oldest global KV blocks to T2 |

Measured in M1.3 on this machine:

- **Spill:** none in any mode. Margins after a 400 MiB reserve per card: 64K 2,268 / 971 MiB; 128K 1,457 / 699 MiB (3080 Ti / Titan V).
- **64K with FP16 global KV:** also fits (1,529 / 731 MiB) and decodes at the same speed.
- **Quality of 8-bit global KV:** it stays further from the reference at long context. On the 32K passkey case the plausible-band deviation is 1.02 nats with 8-bit and 0.46 with FP16.
- **[decision 2026-12-02]** 64K uses FP16 global KV by default. When the drafter (5.7) is enabled it drops to 8-bit, to keep room for the drafter on the Titan V. 128K stays 8-bit.

KV spill design: global KV is stored in fixed-size blocks. When a device budget is exceeded the oldest blocks move to pinned host memory and are streamed back per attention call. Spill is placed on the 3080 Ti side wherever possible because of its wider PCIe link. Expert-weight spill (T2/T3) exists as a mechanism but is not expected to trigger with this model at these budgets; it is exercised by tests with artificially reduced budgets.

### 5.7 Speculative decoding with the drafter (DSpark)

- The drafter proposes a short block of tokens; the main model verifies them in one batched forward pass; accepted tokens are emitted together.
- Drafter placement: Titan V, next to the LM head, whose weights it shares.
- Reference: llama.cpp PR #32218, merged into the b12779 oracle. Unsloth measured about 1.1–1.2× over no drafter with greedy decoding there, so the auto-disable rule below matters.
- Acceptance rate and net speed-up are reported in telemetry. The feature is switchable per request and disabled automatically when measured speed-up falls below 1.0.
- **[decision 2026-12-08]** On by default in 32K mode; off by default in 64K mode (enabling it drops global KV to 8-bit); not available at 128K.

Measured in M1.4 (`docs/reports/m1.4-telemetry-mtp.md`):

- **Cost of verifying.** Each verified token reads close to a full extra set of expert weights (8 of 128 experts per evaluation, little overlap between neighbouring tokens). A chunk of 2 / 4 / 8 tokens costs 1.47 / 2.14 / 3.47 single steps.
- **Adaptive draft length.** The loop drafts the length with the most expected tokens per millisecond, from measured round times and per-position acceptance; it usually settles on 2–4. Length 0, a plain step, is the auto-disable.
- **Partial acceptance** rolls back the short-convolution state from a per-chunk input history. There is no checkpoint and no second forward pass.
- **Gain:** 1.07× at 64K and 1.05× at 32K, over 13 prompts. The output is identical to plain decoding.
- **Memory:** 777 MiB on the Titan V at 64K (641 MiB at 32K). The drafter does not fit beside the 128K caches.

### 5.8 Session and prefix reuse

- Single active stream. The KV state of the most recent conversation stays resident.
- Common prefix detection: a new request that shares a token prefix with resident state reuses it.
- As built (M1.6): append-only. The session holds the last prompt and its output minus the final token; a prompt that extends exactly that is prefilled from where it ends, anything else is prefilled in full (the convolution and sliding-window state cannot be rewound). Image positions match only the same image content. Recipe and fields: `docs/contracts/ipc.md`.
- **[decision]** KV snapshots to disk for fast chat switching are deferred until after Phase 6.

### 5.9 Correctness harness

- CPU reference backend must match llama.cpp logits on a fixed prompt set within a stated tolerance, with identical arg-max wherever llama.cpp prefers its token by at least 1 nat. Stated tolerance (M1.1): 0.6 nats on tokens with log-prob ≥ −2, about twice llama.cpp's own CPU-vs-GPU spread. Tokens with log-prob ≥ −5: **[decision 2026-12-08]** mean over a case's steps ≤ 0.3 nats and every step ≤ 1.2 (was a 0.8 maximum, which sits at the noise floor of chunked prefill; M1.5 report). Near-tie flips are reported, not failed; llama.cpp's own backends disagree at such points.
- Every CUDA kernel has a unit test against the CPU kernel.
- End-to-end: dual-GPU output matches the CPU reference under the same criterion.
- Deterministic mode: fixed seed, fixed kernel selection, used by replay (section 6).
- Vision (M1.6): the encoder matches llama.cpp's CPU encoder to cosine ≥ 0.99987 per token (mean 0.999997) on the fixed image set (`eval/vision/images`). Image prompts against the llama.cpp oracle: no decisive flips, worst 0.70 nats in the likely band; the FP32 CPU reference shows the same deviation at the same step, and the CUDA engine matches that reference within 0.05 nats. **[decision 2026-12-08]** Image prompts: the CUDA engine is held to the FP32 CPU reference (0.05 nats); against llama.cpp the bands are 0.8 (likely) / 1.0 (plausible), no decisive flips.

### 5.10 Findings from the llama.cpp two-card investigation

Source: `~/doli-investigation/REPORT.md` (llama.cpp build 12779, measured on this machine).

Two causes multiply each other:

1. **A property query on every cross-device copy.** Any `-ot` tensor override disables llama.cpp's pipeline parallelism; in that mode the scheduler calls an uncached `cudaGetDeviceProperties` for every input copied between devices. That call costs about 0.8 ms on the 3080 Ti and 0.04 ms on the Titan V. Every Q4 placement that fits requires `-ot`.
2. **Loop passes are placed by cache slot, weights by physical layer.** llama.cpp splits devices over 48 slots plus output. Passes 2 and 3 of the loop reuse the weights of layers 6–17 but get their own slot device for KV, convolution state and norms. Unless the whole core and all its slots share one card, each looped evaluation crosses cards about 18 times and copies its KV view across.

| Configuration (Q4_K_M, 64K, 8-bit KV, all in VRAM) | Splits per token | Tokens/s |
|---|---|---|
| Per-layer expert override (first attempt) | 605, with 916 cross-device copies | 2.5 |
| Same, with the property query skipped (one-line reorder) | 605 | 20.7 |
| Core and all its slots on the Titan V, experts of layers 19–23 on the 3080 Ti, stock build | 15 | 21.7 |
| Same placement, patched build | 15 | 33.5 |

Stock command for the 21.7 tokens/s configuration:

```bash
CUDA_DEVICE_ORDER=PCI_BUS_ID llama-server \
  -m ~/models/inkling-2-mini/Inkling-2-Mini-UD-Q4_K_M.gguf \
  -c 65536 -fa on -ctk q8_0 -ctv q8_0 -fit off -ngl 99 -b 512 -ub 128 \
  -ts 11,89 -ot "blk\.(19|2[0-3])\.ffn_.*exps.*=CUDA0" --port 8099
```

Other measured facts used elsewhere in this document:

- In the 33.5 tokens/s run the Titan V accounts for about 23 ms of the 30 ms per token and is the bottleneck; the loop core sits on the slower card because llama.cpp cannot express the placement in 5.3.
- Speed falls gently with filled context in the good placement: 33.5 / 32.0 / 29.6 tokens/s at 0 / 8K / 32K.
- CUDA graphs change speed by 1–4% only; kernel-launch overhead is not the bottleneck for this model.
- The 3080 Ti's externally used memory drifts between about 2.0 and 2.3 GB; a nearly full card failed on a second request.

Not yet measured: decode speed with the core on the 3080 Ti.

---

## 6. Telemetry and model analytics

Requirement: capture must not reduce decode throughput by more than 1%, verified by an automated A/B benchmark in CI-style local runs.

### 6.1 Tiers

| Tier | When | Captured | Mechanism |
|---|---|---|---|
| A: always on | Every token | 48 × 8 expert ids and gate weights, router entropy per evaluation, per-stage wall time (prefix, pass 1–3, suffix, sampling), hop time, tier hits, MTP accept count | Written by existing kernels into a per-device GPU ring; copied to host with the token result; pushed to shared memory |
| B: sampled | Every Nth token (default 16) | Residual norm per evaluation, loop-pass delta (norm of change between passes 1→2 and 2→3 per core layer), attention entropy for global layers, KV occupancy | Small extra reductions on already-materialised tensors |
| C: replay | On demand, after the fact | Logit lens per evaluation, full attention maps for chosen layers, per-expert output norms | Deterministic re-run of a stored request with capture enabled; live path untouched |

Implemented in M1.4:

- **Frames** are a fixed 2,000 bytes, with Tier A and B fields. They cover generated tokens; prompt tokens have none **[decision 2026-12-08]**. Wire format: `docs/contracts/telemetry.md`.
- **Stage times** come from GPU global-timer stamps, which keep working inside replayed CUDA graphs.
- **Tier C** is `doli-replay --tierc`. The logit lens applies the output norm and LM head to each visit's residual, not to the depth-mixed output state.

### 6.2 Record model

- **Run:** id, chat id, prompt hash, token ids, seed, sampler settings, plan id, engine build, timings summary. The engine-side record (`run.json`, M1.4) adds what replay needs: the draft tokens of every speculative round, the number of sampling candidates, the mode, KV precision and ubatch.
- **Token frame (Tier A):** fixed-size binary record, about 1 KB. Stored in append-only trace files per run; indexed in PostgreSQL.
- **Retention [decision 2026-12-11]:** a run's directory (trace file and replay record; about 2 KB per generated token measured) is kept for 7 days (server config `run_retention_days`; 0 keeps everything). After that the run keeps its summary, timings and aggregates, so history and analytics stay, but it has no frames to play back and cannot be replayed. Deleting a chat or project deletes its runs, their aggregates, replays of them and their directories. Disk use of run records and the database is shown on the System screen.
- **Aggregates:** per-run and per-project expert usage histograms, co-activation matrices per layer, loop-delta summaries. Computed by the server after a run ends.

### 6.3 Derived analytics

- Expert usage distribution per layer and per loop pass; dead and dominant experts.
- Expert co-activation graph.
- Routing stability across the three passes of the same layer.
- Loop convergence: how much each extra pass changes the residual stream, by layer and by token type (reasoning vs answer tokens).
- Routing by content class: code, prose, tool calls, retrieved context.
- Throughput decomposition: time share per device, per stage, hop cost, spill cost.

---

## 7. Backend (`doli-server`)

### 7.1 Stack

Drogon (HTTP, SSE, async PostgreSQL client), nlohmann/json or Drogon's JSON, spdlog, cmark-gfm for Markdown parsing, libcurl for web search.

### 7.2 Request gating

- One generation at a time. A global FIFO queue holds further requests; position and wait state are streamed to the client.
- Retrieval (embedding, reranking) runs before the generation slot is taken so CPU work does not overlap GPU decode.
- Cancellation propagates to the engine within one token.

### 7.3 API surface

| Area | Endpoints |
|---|---|
| Chats | `GET/POST /api/chats`, `GET/PATCH/DELETE /api/chats/{id}`, `GET /api/chats/{id}/messages`, `GET /api/images/{id}` (an image attached to a user message) |
| Generation | `POST /api/chats/{id}/messages` → SSE stream: `queue`, `status`, `reasoning`, `token`, `tool_call`, `tool_result`, `citation`, `stats`, `done`, `error` |
| Control | `POST /api/generation/cancel`, `GET /api/queue` |
| Projects | `GET/POST /api/projects`, `GET/PATCH/DELETE /api/projects/{id}` |
| Tables | `GET/POST /api/projects/{id}/tables` (CSV upload), `GET/DELETE /api/projects/{id}/tables/{name}` (M2.2) |
| Documents | `POST /api/projects/{id}/documents` (multipart .md/.mdx, folders), `GET /api/projects/{id}/documents`, `GET/DELETE /api/documents/{id}`, `POST /api/documents/{id}/reindex` |
| Search | `POST /api/projects/{id}/search` (debug view of hybrid retrieval with scores) |
| Runs | `GET /api/runs`, `GET /api/runs/{id}`, `GET /api/runs/{id}/frames` (binary, ranged), `POST /api/runs/{id}/replay` |
| Analytics | `GET /api/analytics/experts`, `/coactivation`, `/loop`, `/throughput` with run/project/time filters |
| Live | `GET /api/live` → SSE: token frames (decimated), device memory, temperatures, TPS |
| System | `GET /api/health` (database and engines; always 200, `status` is `ok` or `degraded`), `GET /api/system` (plan, devices, engine state), `POST /api/system/engine/restart`, `POST /api/system/context-mode` |
| Settings | `GET/PUT /api/settings` (sampler defaults, context mode, global KV precision `kv_precision` (M2.4), web search key, telemetry tier B rate) |
| Prompts | `GET/POST /api/prompts`, `POST /api/prompts/{id}/activate` |
| Evaluation | `GET /api/evals`, `POST /api/evals/runs`, `GET /api/evals/runs/{id}`, `POST /api/evals/runs/{id}/cancel` (added in M2.4; spec 8.4) |
| Web app | `GET /` and every path outside `/api`: the built web app (`web/dist`, config `web_root`; M3.5). The M2.4 minimal chat page is gone |

The contract for every endpoint is [`contracts/openapi.yaml`](contracts/openapi.yaml), with the event streams in [`contracts/sse.md`](contracts/sse.md) and recorded examples in [`contracts/fixtures/`](contracts/fixtures/) (M2.5). Errors are `{"error": {"code", "message"}}`; when PostgreSQL cannot be reached a request gets 503 `database_unavailable` within `database.timeout_ms` (default 5 s).

Chat types: **ad hoc** (no retrieval tools) and **project** (retrieval and document tools bound to one project).

### 7.4 Retrieval pipeline

**Ingest**

1. Accept `.md` / `.mdx`. MDX: strip `import`/`export` lines and JSX blocks, keep prose and fenced code.
2. Parse to a heading tree with cmark-gfm. Preserve front matter as metadata.
3. Chunk by heading section with a token cap (default 512, overlap 64). Code fences and tables are never split mid-block where avoidable. Each chunk stores its heading path, line range and document id.
4. Embed with Qwen3-Embedding-0.6B on CPU (1,024-dim vectors, document side without instruction prefix; verified in M1.6, P2-b).
5. Store text, `tsvector`, and vector in one transaction. Content hash per document allows incremental re-index.

**Query**

1. Dense: embed the query with the task instruction prefix; top 40 by cosine via HNSW, filtered by project.
2. Sparse: PostgreSQL full-text search, top 40.
3. Fuse with reciprocal rank fusion; keep 30.
4. Rerank with Qwen3-Reranker-0.6B on CPU; keep top 8 (configurable). Candidate count is the main latency control.
5. Assemble context with stable citation ids `[doc:chunk]`.

**Hybrid follow-up tools** (project chats only)

| Tool | Purpose |
|---|---|
| `rag_search(query, k)` | Run the pipeline above again with a new query |
| `doc_outline(document)` | Heading tree with line ranges |
| `doc_read(document, start_line, end_line)` | Exact text |
| `doc_grep(pattern, document?)` | Literal or regex search across the project or one document |

### 7.5 Other tools

| Tool | Notes |
|---|---|
| `web_search(query)` | Ollama web search API. Enabled per chat; the model decides when to call it. Needs an API key in settings. The only outbound network call. **[decision 2026-12-09]** `POST https://ollama.com/api/web_search` `{query, max_results ≤ 10}`, Bearer key; no published limits, so Doli caps result size and retries one 429 |
| `web_fetch(url)` | Optional, same provider, same toggle |
| `table_query(sql)` | **[decision 2026-12-09]** Data analysis over CSV files and Markdown tables loaded into a per-project PostgreSQL schema, executed with a read-only role and statement timeout. CSV in M2.2, Markdown tables with ingest in M2.3. The role is a separate login per project (not `SET ROLE`), so SQL cannot switch back to the server's role |

### 7.6 Agent loop

- Tool calls are emitted in the model's native tool-call format; the sampler constrains tool-call JSON to the schema.
- Maximum tool rounds per turn: 8 (configurable). Each round is visible in the stream.
- Context budget at 64K: system + tools ≤ 3K; retrieved context ≤ 12K; output reserve 8K; remainder for history. When history exceeds its share, the oldest turns are summarised by the model into a pinned summary message.
- Images: accepted on user messages, encoded by the vision tower, counted against the context budget.

### 7.7 Data model

| Table | Key columns |
|---|---|
| `projects` | id, name, description, settings |
| `documents` | id, project_id, path, content_hash, token_count, status |
| `chunks` | id, document_id, ordinal, heading_path, line_start, line_end, text, tsv, embedding `vector(1024)` |
| `chats` | id, project_id (nullable), title, context_mode, web_search_enabled |
| `messages` | id, chat_id, role, content, reasoning, tool_calls, citations, run_id |
| `runs` | id, chat_id, prompt_version_id, seed, sampler, plan_id, timings, trace_path |
| `run_aggregates` | run_id, expert_hist, loop_stats, throughput_breakdown |
| `prompt_versions` | id, name, body, active, created_at |
| `eval_cases`, `eval_results` | regression prompts and scored outputs per engine build / prompt version |
| `settings` | key, value |

Indexes: HNSW on `chunks.embedding`, GIN on `chunks.tsv`, both scoped by project through a partial or composite strategy chosen in Phase 6.

---

## 8. Doli: assistant behaviour and operations

### 8.1 Persona

- Name: Doli. Presented as a female assistant: warm, direct, concise, practical.
- Scope: day-to-day tasks, document questions, data analysis, explanations of the user's own project material.
- Grounding: in project chats, answers cite retrieved chunks; when retrieval is empty or weak, Doli says so and offers to search inside documents or the web (if enabled).
- No claims of actions it did not perform; tool results are always shown.

### 8.2 Prompt management

- System prompt, tool descriptions and summarisation prompt are versioned rows in `prompt_versions`. One active version per kind.
- Every run records the prompt version, so behaviour changes are traceable.

### 8.3 Reasoning effort policy

| Situation | Default effort |
|---|---|
| Ad hoc short chat | low |
| Project chat with retrieval | medium |
| Explicit "think harder" toggle or analysis tasks | high |
| Tool-call formatting rounds | minimal |

User can override per chat.

### 8.4 Evaluation and regression

- A small fixed evaluation set: retrieval questions over a reference project (with expected citations), tool-use cases, formatting cases, refusal-to-guess cases.
- Run on every engine build that changes kernels or quant handling, and on every prompt version change.
- Tracked: answer checks, citation precision, tool-call validity, TPS, time to first token.

### 8.5 Operational records

Per run: queue wait, retrieval time (embed, search, rerank), prefill time and rate, decode rate, MTP acceptance, tool rounds, tokens in/out, device memory peaks, spill events.

---

## 9. Frontend

### 9.1 Stack

React 18+, TypeScript, Vite, TanStack Query for server state, Zustand for UI state, React Router, WebGL2 for analytics views (regl or three.js, chosen in Phase 7), EventSource for streams. Served as static files by `doli-server`.

### 9.2 Visual system

| Token | Value |
|---|---|
| Background | `#000000` (true black for OLED) |
| Surface | `#0A0A0A`, raised `#111111` |
| Hairline borders | `#1C1C1C` |
| Primary accent | Cyan `#00E5FF` |
| Secondary accent | Green `#00FF9C` |
| Text | `#EDEDED` primary, `#8A8A8A` secondary |
| Danger | `#FF4D5E` |

- Cyan: interactive elements, focus, links, the 3080 Ti in device views.
- Green: success, healthy state, accepted tokens, the Titan V in device views.
- **RGB motion** is reserved for processing and loading only: an animated spectrum sweep on the composer border while generating, on skeleton loaders, on the queue indicator and on the ingest progress bar. Static UI never uses the spectrum.
- Elevation by borders and subtle glow, not by grey fills, to keep pixels off.
- Monospace for token, metric and code views. Respect `prefers-reduced-motion` by replacing sweeps with a steady accent.

### 9.3 Screens

| Screen | Contents |
|---|---|
| **Chat** | Chat list (ad hoc and per project), message stream with collapsible reasoning, tool-call cards, citation chips that open the source chunk, image attach, context-mode and effort selectors, web-search toggle, live TPS and context meter, queue state |
| **Projects** | Project list, per-project documents, drag-and-drop folder upload of `.md`/`.mdx`, ingest status, re-index, chunk browser |
| **Library** | Document viewer with rendered Markdown, heading outline, chunk boundaries overlay, retrieval debugger (dense, sparse, fused, reranked scores side by side) |
| **Dashboard** | Live and historical model analytics (9.4) |
| **Runs** | Run list with filters; run detail with token timeline, per-token routing, replay launcher and replay results |
| **System** | Placement plan per tier, device memory bars, temperatures, engine state, restart, context-mode switch, build info |
| **Settings** | Sampler defaults, telemetry rate, web search key, prompt versions with diff and activate, evaluation results |

### 9.4 Dashboard views (WebGL)

1. **Routing grid:** 48 columns (layer evaluations in execution order, the three loop passes visually grouped) × 128 experts. Live intensity per token; history as a heat map.
2. **Expert graph:** nodes are experts, edges are co-activation strength; filter by layer, pass, project, content class.
3. **Loop view:** per core layer, the change between passes 1→2 and 2→3 over the token timeline.
4. **Token timeline:** per-token stage timing stacked by device, hop cost, MTP accepted spans.
5. **Throughput:** TPS, time to first token, prefill rate over time; split by context mode.
6. **Memory:** per-device tier occupancy, KV growth, spill events.

Live views consume the decimated SSE feed; historical views fetch binary frame ranges and decode in a Web Worker.

---

## 10. Delivery phases

| Phase | Scope | Exit criteria |
|---|---|---|
| **0. Foundation** | Repo, CMake, toolchain pin (driver 580, CUDA 12.8), bge-m3 relocation, GGUF tensor inventory. Done: two-card slowdown root cause and hand-off cost (section 5.10). Optional: one llama.cpp run with the core on the 3080 Ti (`-dev CUDA1,CUDA0`) for a pre-build speed reading | All **[verify]** items in section 3 resolved; reference llama.cpp build (stock, section 5.10 command) kept as the correctness oracle |
| **1. CPU reference** | GGUF loader, tokenizer, chat template, full `inkling2_loop` graph on AVX-512, sampler | Logits match llama.cpp within tolerance; greedy outputs identical on the prompt set |
| **2. CUDA single device** | All kernels on sm_86, then sm_70; KV manager; prefill batching | Each kernel matches CPU; a reduced configuration runs end to end on each card alone |
| **3. Dual GPU** | Placement planner, hand-off, 8-bit KV, context modes, spill tiers | 64K runs with no spill; decode TPS ≥ llama.cpp baseline; 128K mode functional; spill verified under reduced budgets |
| **4. Telemetry + MTP** | Tier A/B capture, shared-memory export, trace files, replay; speculative decoding | Telemetry overhead ≤ 1%; replay reproduces a run token for token; MTP shows measured net speed-up or is auto-disabled |
| **5. Server** | Drogon API, IPC, queue, SSE, agent loop, tools, vision input, web search | All endpoints in 7.3; cancellation within one token; engine restart without server restart |
| **6. Retrieval + Doli** | Aux engine role (Qwen3 graphs), ingest, hybrid search, rerank, document tools, `table_query`, prompt versions, evaluation set | Retrieval evaluation passes agreed thresholds; project chats cite correctly |
| **7. Frontend** | All screens, theme, WebGL dashboard | Feature-complete against section 9; 60 fps on routing grid during live decode |
| **8. Hardening** | Soak tests, failure injection, packaging, docs | 8-hour soak with no leak; documented install on clean Ubuntu 24.04 |

A minimal chat page is brought up at the end of Phase 5 so the system is usable daily before Phase 7.

---

## 11. Performance and quality targets

| Metric | Target |
|---|---|
| Decode TPS at 64K, Q4_K_M | Floor: 33.5 tokens/s, the best patched llama.cpp result with the core on the Titan V. The engine places the core on the 3080 Ti and is expected to exceed this. Improved further by MTP (Phase 4). Phase 2 single-device timings (M1.2): <ul><li>Projected dual-GPU decode is 43 tok/s at 64K with the M1.2 kernels.</li><li>The weight-and-KV bandwidth bound is about 130 tok/s.</li><li>**Stretch target [decision 2026-12-02]: 60 tok/s at 64K.** M1.3 measured 50.2 tok/s; Phase 1 gate: 60.1 tok/s at 65K.</li></ul> |
| Decode slowdown with filled context | **[decision 2026-12-08]** ≤ 2.5 ms per token from empty to 32K (was ≤ ~12%, which penalises a faster empty step). M1.5: 1.89 ms (14.7%); Phase 1 gate: 1.95 ms; llama.cpp's best placement: 3.6 ms |
| Telemetry overhead | ≤ 1% decode TPS with Tier A + B on. M1.4: +0.49% (empty context), +0.19% (65K); Phase 1 gate: +0.5% (65K) |
| Time to first token, warm prefix | Dominated by new tokens only |
| Rerank latency | Reported; candidate count tuned to keep retrieval under an agreed bound. M1.6 (CPU, 6 threads, 512-token chunks): query embedding 20.7 ms; 30 candidates in 8.46 s (2,095 tok/s; llama.cpp CPU 23.2 s) |
| Engine recovery | Automatic restart and model reload after a fault. M1.6: start to first `pong` 3.6 s (LLM role, also after `kill -9`), 0.31 s (aux role); exit statuses in `docs/contracts/ipc.md` |
| Numerical agreement | Arg-max identical to reference on the validation set |

Absolute TPS numbers are set after Phase 0 baselines; none are assumed here.

---

## 12. Risks

| Risk | Mitigation |
|---|---|
| Core on the 3080 Ti does not fit beside the display (llama.cpp needed about 10.3 GB for an equivalent layout) | bge-m3 moves to the Titan V; scratch target of 500 MiB; LM head and vision encoder can move to the Titan V |
| Externally used memory on the 3080 Ti drifts by a few hundred MiB | Planner keeps a fixed reserve on that card and re-reads free memory before each context-mode switch |
| Scratch memory exceeds the 500 MiB target | Chunked prefill; in-place expert application; margins in 5.4 absorb up to about 1 GB per card at 64K |
| Global-layer set differs from the assumed 5/11/17/23 | Closed in M1.0: the GGUF metadata confirms 5/11/17/23 and the KV arithmetic stands |
| NVFP4 experts (77% of weight bytes) have no hardware support on either card | Decode fused into the mat-vec, with exact FP16-bit construction of E2M1 values. Measured in M1.2: 48% (3080 Ti) and 46% (Titan V) of copy bandwidth on single-expert matrices. The suffix is not the bottleneck: 3.3 ms per token at 64K against 15.9 ms for the core |
| Titan V margin at 128K is about 780 MiB after the measured layer sizes | Move the LM head to the 3080 Ti or host RAM; planner reserve per card |
| Drafter and vision weights are separate files | Sources pinned in `deploy/models.md`; both features are optional. The drafter oracle is an unmerged llama.cpp PR whose format has changed before |
| Volta kernels much slower than Ampere for the suffix layers | Cost table drives placement; option to shift layer 18+ onto the 3080 Ti at the price of an extra hop. M1.2 cost tables: Titan V layer evaluations take 1.3–1.4× as long as the 3080 Ti's, in line with bandwidth (`bench/calibration/`) |
| 8-bit KV hurts quality at long context | A/B on the evaluation set; FP16 fallback for 32K/64K where memory allows |
| MTP gains are small on this hardware | Auto-disable; no dependency from other features |
| Toolchain frozen at CUDA 12.8 | Accepted; isolated in a container image or pinned apt sources |
| Web search API changes | Thin provider interface; feature is optional |

---

## 13. Open decisions

1. ~~Data analysis scope for `table_query`~~: closed 2026-12-09, as proposed (7.5).
2. KV snapshot to disk for instant chat switching: after Phase 6 or never.
3. ~~WebGL library: regl or three.js.~~ **[decision 2026-12-11]** regl, from the M3.4 spike.
4. Whether the embedding table lives in host RAM by default.
5. ~~Product name on the interface: "Doli" for both the suite and the assistant, or a separate suite name.~~ **[decision 2026-12-11]** "Doli.cpp" on the interface.

---

## 14. Repository layout

```
doli/
  engine/
    gguf/  tokenizer/  tensor/  backend/{cpu,cuda}/
    graph/{inkling2_loop,qwen3}/
    placement/  kv/  sampler/  mtp/  vision/  telemetry/  ipc/
    tools/        # bench, validate, inventory, replay CLI
    tests/
  server/
    api/  queue/  agent/  rag/  tools/  db/  supervisor/  config/
    migrations/
    tests/
  web/
    src/{app,screens,components,gl,state,api,theme}/
  eval/           # evaluation cases and reference project
  deploy/         # systemd units, container image, pinned toolchain
  docs/
```

---

## 15. References

- Inkling 2 Mini announcement: https://thinkingmachines.ai/news/inkling-2-mini/
- Inkling 2 Mini config: https://huggingface.co/thinkingmachines/Inkling-2-Mini/blob/main/config.json
- Inkling 2 Mini GGUF (ggml-org): https://huggingface.co/ggml-org/Inkling-2-Mini-GGUF
- Transformers model doc: https://huggingface.co/docs/transformers/v5.24.0/en/model_doc/inkling2_loop
- NVIDIA architecture support guidance: https://developer.nvidia.com/blog/navigating-gpu-architecture-support-a-guide-for-nvidia-cuda-developers
