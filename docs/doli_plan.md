# Doli: Delivery Plan — Three Major Phases

Version 0.1 · 2026-11-27 · Companion to `doli_spec.md` (v0.3)

The spec's delivery table (section 10) lists nine phases (0–8). This plan groups them into three major phases. Each major phase gets its own branch and they run strictly in sequence: a phase starts only after the previous one has met its exit criteria and been merged to `main`.

| Major phase | Branch | Spec phases absorbed | Ends with |
|---|---|---|---|
| **1. LLM backend** | `phase-1/llm-engine` | 0, 1, 2, 3, 4, engine parts of 6 and 8 | `doli-engine --role=llm` and `--role=aux` running Inkling 2 Mini on both GPUs, verified against llama.cpp, frozen IPC + telemetry contract |
| **2. Platform backend** | `phase-2/platform` | 5, 6 (incl. aux engine role), server parts of 8 | `doli-server` with full API, RAG, agent loop and tools, tested end to end against the real engine; frozen HTTP/SSE contract |
| **3. Frontend** | `phase-3/frontend` | 7, rest of 8 | React/TS app feature-complete against spec section 9; whole-system soak and packaging |

---

## 0. Working rules

### Branching

- `main` holds only merged, gate-passed phase work plus docs.
- Each phase branch is cut from `main` at the moment the previous phase merges. Short-lived topic branches (`phase-1/kv-manager`, `phase-2/ingest`, …) merge into the phase branch, not into `main`.
- Milestones inside a phase are tagged on the phase branch (`p1-m3`, …) so any milestone can be rebuilt and benchmarked later.
- A phase merges to `main` through one PR whose description links the gate report (test output, benchmark numbers, open-issue list).
- Spec or doc fixes found mid-phase go into the phase branch and travel with the merge.

### Contracts at phase boundaries

Sequential phases only work if the downstream phase can build against something stable. Each phase ends by freezing a written contract that the next phase consumes:

| Boundary | Contract (file) | Content |
|---|---|---|
| 1 → 2 | `docs/contracts/ipc.md` | Socket framing, request/response/stream messages, cancellation, health, error codes, engine lifecycle |
| 1 → 2 | `docs/contracts/telemetry.md` | Tier A token-frame binary layout, Tier B sampled record, shared-memory ring layout, trace file format, plan JSON |
| 2 → 3 | `docs/contracts/openapi.yaml` | Every endpoint in spec 7.3 with request/response schemas |
| 2 → 3 | `docs/contracts/sse.md` | Event names and payloads for the chat stream and `/api/live`; binary frame-range format for `/api/runs/{id}/frames` |

Changing a frozen contract later is allowed but needs a version bump and a note in the PR.

### Test tiers

GPU and model tests cannot run in hosted CI, so every test is labelled and run locally (CTest labels / Vitest projects):

| Label | Needs | Runs |
|---|---|---|
| `unit` | Nothing | Every commit |
| `cpu-model` | GGUF files on disk | Before each milestone tag |
| `gpu` | One or both cards | Before each milestone tag |
| `bench` | Both cards, idle machine | Gate reports; results appended to `bench/history.csv` |
| `db` | Local PostgreSQL + pgvector | Phase 2 onwards, every commit touching `server/` |

---

## Phase 1 — LLM backend build and verification

**Branch:** `phase-1/llm-engine` · **Spec phases:** 0, 1, 2, 3, 4 · **Directories:** `engine/` (both roles), `deploy/` (toolchain only), `bench/`

Goal: a standalone `doli-engine --role=llm` that loads `Inkling-2-Mini-UD-Q4_K_M.gguf`, places it across both GPUs as in spec 5.3, decodes faster than the 33.5 tok/s floor at 64K, emits telemetry at ≤ 1% cost, and is proven numerically correct against llama.cpp.

### M1.0 Foundation (spec phase 0)

- Repo skeleton per spec section 14 (engine part only), CMake 3.28+, C++20, `CMAKE_CUDA_ARCHITECTURES="70;86"`.
- Pin the toolchain: driver branch 580, CUDA toolkit version (see open item P1-a), GCC 13. Record in `deploy/toolchain.md`; container image or pinned apt sources.
- Move the other project's bge-m3 to the Titan V; re-measure free VRAM on both cards and record it.
- `engine/tools/inventory`: dumps the GGUF tensor directory, quant types, sizes and metadata to JSON.
- Resolve every **[verify]** in spec section 3 from the GGUF metadata and HF config: global-layer set (5/11/17/23?), soft-capping, relative bias parameters, convolution kernel, MTP and vision tensor shapes. Re-run the KV arithmetic if anything differs.
- Keep the stock llama.cpp build 12779 and the section 5.10 command as the correctness and speed oracle. Script it: `bench/oracle/run_llamacpp.sh`.
- Build the reference prompt set (`eval/engine_prompts/`): short, long (8K/32K), code, tool-call, multilingual, reasoning-effort variants. Capture oracle logits (top-k) and greedy outputs.
- Optional: llama.cpp run with the core on the 3080 Ti (`-dev CUDA1,CUDA0`) for a pre-build speed reading.

**Exit:** all [verify] items closed in the spec; inventory JSON committed; oracle outputs captured.

**Status (2026-12-02):** done. bge-m3 moved to the Titan V on 2026-12-02 and free VRAM was re-measured (spec 2.1). The optional core-on-3080 Ti llama.cpp reading was not run. Report: `docs/reports/m1.0-foundation.md`.

### M1.1 CPU reference (spec phase 1)

- `gguf` mmap loader; quant decode for Q4_K, Q5_K, Q6_K, Q8_0 (and whatever the inventory shows).
- `tokenizer`: BPE + chat template from GGUF metadata, reasoning-effort control, tool-call format, image placeholders.
- `backend/cpu` AVX-512: matmul, norms, activations, attention (local ring + global), short convolution, relative bias, MoE routing, soft-cap; thread pool.
- `graph/inkling2_loop`: full 24-layer graph with the 3-pass loop over layers 6–17, per-pass KV and convolution state.
- `sampler`: temperature, top-p, min-p, repetition; grammar/JSON constraint for tool calls.
- `engine/tools/validate`: runs the prompt set and compares with oracle.

**Exit:** tokenizer round-trip identical to llama.cpp on the prompt set; logits within stated tolerance; greedy outputs identical for N tokens.

**Status (2026-12-02):** done except the grammar/JSON constraint for tool calls, moved to M1.5 (with the IPC request lifecycle). Tokenizer and chat format identical to llama.cpp on every case. The greedy-identity criterion was restated after measuring that llama.cpp's own CPU and GPU builds diverge at near-ties: arg-max must agree wherever the oracle leads by ≥ 1 nat, log-probs within 0.6 nats (likely tokens) and 0.8 (plausible tokens), about twice llama.cpp's own spread. Report: `docs/reports/m1.1-cpu-reference.md`.

### M1.2 CUDA single device (spec phase 2)

- `backend/cuda` kernels per spec 5.2: quantized mat-vec (decode) and mat-mul (prefill), MoE gather-and-apply, local and global attention, convolution, fused norms/residual/soft-cap, cuBLAS fallback. sm_86 first, then sm_70.
- `kv` manager: per-evaluation caches, local ring buffers, FP16 and 8-bit global storage.
- Chunked prefill with the 500 MiB scratch target; no materialised expert-weight copies.
- Per-kernel unit tests against the CPU kernel (`gpu` label), on each architecture.
- Reduced configuration (e.g. Q2 or fewer layers/experts resident) runs end to end on each card alone.
- Per-device cost table from a calibration run (input for the planner).

**Exit:** every kernel matches CPU on both architectures; reduced model end to end on each card; Phase 2 kernel timings recorded → set the stretch TPS target (spec section 11).

**Status (2026-12-02):** done; the stretch target awaits a decision (proposed: 60 tok/s at 64K).

- Every kernel matches the CPU reference on both cards.
- The full Q4_K_M model runs on each card alone, with experts that do not fit kept in pinned host RAM. Both cards pass the M1.1 gate on all 13 prompts (up to 32K) with identical numbers.
- Scratch is 177 MiB at ubatch 256. Expert weights are copied only in the single-card configuration, which stages host-resident layers for prefill.
- cuBLAS turned out to be unnecessary.
- Tensor-core prefill and kernel fusion move to M1.3.
- Calibration: `bench/calibration/`. Projected dual-GPU decode at 64K: 43 tok/s.
- Report: `docs/reports/m1.2-cuda-single-device.md`.

### M1.3 Dual GPU (spec phase 3)

- `placement` planner: inputs and tiers T0–T3 per spec 5.5; plan logged as JSON.
- Execution per spec 5.3: Titan V prefix → 3080 Ti core (3 passes) → Titan V suffix + head + sampling. Host-staged hand-off with transfer/compute overlap during prefill.
- Measure and close the hop-payload [verify] (attention-residual bank size).
- Context modes 32K / 64K / 128K; mode switch re-reads free memory.
- KV spill to pinned host (T2) in fixed blocks; expert spill (T3) mechanism exercised with artificially reduced budgets.
- Enforce the per-token rules (no device queries after init; KV never crosses cards).
- Carried from M1.2:
  - Prefill GEMMs on tensor cores (FP16 on both cards, INT8 on sm_86) and tiled prefill attention. Today's prefill is 533 tok/s at an empty context on the 3080 Ti, falling to 162 at 64K.
  - Decode kernel fusion and NVFP4 mat-vec tuning toward the stretch target.
  - T2 expert staging overlapped with compute.
  - Sampling on the Titan V.

**Exit:** 64K runs with zero spill; dual-GPU output matches the CPU reference under the M1.1 criterion (arg-max on decisive steps, banded log-prob bounds); decode ≥ 33.5 tok/s at 64K with filled-context slowdown ≤ ~12% to 32K; 128K functional; spill verified under reduced budgets.

**Status (2026-12-02):** done except the slowdown target.

- **Met:**
  - 64K and 128K with zero spill (64K margins: 2,268 and 971 MiB).
  - Matches the CPU reference on all cases.
  - 50.2 tok/s decode at 64K.
  - 128K functional: passkey found in a 118K-token prompt.
  - Spill exact under reduced budgets.
- **Not met:** the empty-to-32K slowdown is 14.5% (2.3 ms, less than llama.cpp's in absolute terms).
- **Measured hand-off:** 18 KB per token to the core, 27 KB back.
- **Carried to M1.4:** tensor-core prefill and tiled prefill attention, prefill overlap of the two cards, decode fusion.
- **Decisions (2026-12-02):** 64K uses FP16 global KV, 8-bit while the drafter is loaded; stretch target 60 tok/s at 64K; the empty-to-32K slowdown target stays open.
- Report: `docs/reports/m1.3-dual-gpu.md`.

### M1.4 Telemetry + MTP (spec phase 4)

- Tier A (every token) and Tier B (sampled) capture per spec 6.1; GPU rings, shared-memory SPSC export, append-only trace files.
- Deterministic mode and replay (Tier C) from a stored request.
- Automated A/B benchmark for telemetry overhead.
- **Before starting:** fetch the mainline DSpark drafter (`deploy/models.md`). PR #32218 turned out to be merged into the b12779 oracle already.
- DSpark block drafter (the spec's "MTP") on the Titan V; batched verification; acceptance rate in telemetry; auto-disable below 1.0× speed-up.

**Exit:** telemetry overhead ≤ 1% measured by the A/B bench; replay reproduces a run token for token; MTP shows net speed-up or auto-disables.

**Status (2026-12-02):** done; all three exit criteria met.

- **Telemetry overhead:** +0.49% at an empty context, +0.19% at 65K (Tier A on every token, Tier B every 16th, trace and shared-memory export).
- **Replay:** greedy and sampled runs with speculative rounds reproduce every token and the routing of every frame.
- **Drafter:** 1.07× at 64K and 1.05× at 32K over 13 prompts. The draft length adapts per round, falling to plain steps where drafting does not pay. The output always equals plain decoding. Acceptance matches llama.cpp's on the same prompts.
- **Decode:** 64.0 / 56.3 / 50.8 tok/s at 0 / 32K / 65K. The empty-to-32K slowdown is 13.6% (M1.3: 14.5%).
- **Not done (carried from M1.3):** tensor-core prefill, tiled prefill attention, prefill overlap of the two cards, decode fusion.
- **Decisions (2026-12-08):**
  - Drafter on by default at 32K only; per request at 64K (where it forces 8-bit global KV); never at 128K.
  - Sampling keeps the top-32 candidate set (same trade-off as llama.cpp's GPU sampling).
  - Prompt tokens get no telemetry frames.
  - The carried performance work becomes M1.5, benchmarked before Phase 2.
  - The aux engine role (Qwen3 embedding and reranker) moves from M2.3 into Phase 1 (M1.6).
- Report: `docs/reports/m1.4-telemetry-mtp.md`. Draft wire format: `docs/contracts/telemetry.md`.

### M1.5 Performance (added 2026-12-08)

Carried from M1.2–M1.4; benchmarked before Phase 2 starts.

- Prefill GEMMs on tensor cores (FP16 MMA on both cards, INT8 on sm_86 where the quant allows).
- Tiled (flash-style) prefill attention for local and global layers.
- Prefill overlap of the two cards: the next ubatch's prefix runs on the Titan V while the core works on the current one.
- Decode kernel fusion and mat-vec tuning toward the 60 tok/s stretch target at 64K; keep working the empty-to-32K slowdown target (≤ ~12%).

**Exit:** prefill rate and TTFT at 8K/32K/64K measured against M1.4 and llama.cpp b12779; decode at 0/8K/32K/64K measured back to back against M1.4; outputs still pass the M1.1 criterion and replay stays exact.

**Status (2026-12-08):** done; two decisions open (validation plausible band, slowdown target). Prefill 1,870–2,440 tok/s (M1.4: 270–420; llama.cpp: 190–540), TTFT 14.9 s at 32K. Decode 62.4 tok/s at 65K and 77.6 empty (M1.4: 51.6 / 64.9). INT8 on sm_86 not needed. Report: `docs/reports/m1.5-performance.md`.

### M1.6 Vision, aux engine, IPC and hand-off

- **Before starting:** fetch `mmproj-F16.gguf` (`deploy/models.md`).
- `vision`: ViT encoder + projector, validated against the oracle on a fixed image set.
- `graph/qwen3` dense graph on the CPU backend; `doli-engine --role=aux` serving Qwen3-Embedding-0.6B and Qwen3-Reranker-0.6B, validated against reference embeddings and scores (closes P2-b). Moved from M2.3 on 2026-12-08; fetch both GGUFs first (`deploy/models.md`).
- `ipc`: Unix-socket length-prefixed protocol, request lifecycle, cancellation within one token, health ping, prefix reuse (spec 5.8).
- Sampler grammar/JSON constraint for tool calls (moved from M1.1).
- Test client `engine/tools/doli-cli` that drives the engine purely over IPC (chat, stream, cancel, mode switch) — this is what Phase 2 replaces.
- Fault behaviour: engine exits cleanly with a status the supervisor can act on; reload time measured.
- Write and freeze `docs/contracts/ipc.md` and `docs/contracts/telemetry.md`.

**Status (2026-12-08):** done. **[decision 2026-12-08]** Vision stays on the CPU for now; image prompts are held to the FP32 reference; argument schemas are checked in `doli-server`; embeddings stay JSON numbers; M1.5's plausible-band and slowdown suggestions adopted (spec 5.9, 11). Vision encoder on the CPU, cosine ≥ 0.99987 per token against llama.cpp; a 640×488 photo encodes in 1.2 s. Aux: embedding cosine ≥ 0.9996 against llama.cpp, query embedding 20.7 ms, rerank of 30 candidates in 8.5 s (llama.cpp CPU: 23.2 s). IPC: cancel in 20 ms, chat turns reuse the held prefix, restart 3.6 s (LLM) / 0.31 s (aux). Contracts frozen. Report: `docs/reports/m1.6-vision-aux-ipc.md`.

### Phase 1 gate (merge to `main`)

1. All `unit`, `cpu-model`, `gpu` tests pass.
2. Validation report: tokenizer, logits tolerance, greedy agreement (CPU, single GPU, dual GPU, with/without 8-bit KV).
3. Bench report: decode TPS at 0/8K/32K/64K, prefill rate, TTFT, aux embed/rerank latency, per-device time share, telemetry A/B, MTP speed-up, VRAM peaks per card.
4. Contracts frozen.
5. 1-hour engine soak over IPC with no leak (full 8-hour soak is in Phase 3).

**Status (2026-12-09):** all five met; ready to merge on your review. 127 of 127 tests pass. Validation: `docs/reports/phase1-validation.md` (every configuration passes; 8-bit KV is judged against the CPU reference, as in M1.3). Bench: `docs/reports/phase1-bench.md` (60.1 tok/s at 65K, 1.95 ms empty-to-32K, telemetry +0.5%, soak clean). The bench found and fixed a drafter crash on prompts over 256 tokens (from M1.5).

---

## Phase 2 — Platform backend build and testing

**Branch:** `phase-2/platform` (cut from `main` after Phase 1 merges) · **Spec phases:** 5, 6 · **Directories:** `server/`, `eval/`, `deploy/` (systemd, DB)

Goal: `doli-server` (Drogon) that supervises both engine roles, serves the full API in spec 7.3, runs RAG and the agent loop, and is tested end to end against the real engine.

### M2.0 Server skeleton and data layer

- Drogon app bound to `127.0.0.1`; config, spdlog, health endpoint.
- PostgreSQL 16 + pgvector; migrations for every table in spec 7.7; `db`-labelled test fixture that creates a throw-away database.
- Supervisor: start, health-check and restart `doli-engine` roles; systemd units for server and PostgreSQL.
- IPC client implementing `docs/contracts/ipc.md`; contract tests against the real engine.

**Status (2026-12-09):** done; decisions 1–6 accepted as recommended [decision 2026-12-09]. `doli-server` on `127.0.0.1:8420` with `/api/health`; all 11 tables of spec 7.7 from compiled-in, checksummed migrations (indexes wait for P2-d in M2.3); supervisor with restart policy on the contract's exit statuses; IPC client. 61 new tests (35 unit, 14 db, 6 cpu-model, 6 gpu), all pass, clean under ASan/UBSan. Through the server: LLM load 3.56 s, `kill -9` to ready 3.75 s (aux 0.50 s), cancel 6–13 ms. Report: `docs/reports/m2.0-server-skeleton.md`.

### M2.1 Serving core (spec phase 5)

- FIFO generation queue (one active generation); queue position streamed.
- Chats, messages, runs endpoints; `POST /api/chats/{id}/messages` SSE stream with every event type.
- Cancellation within one token; engine restart without server restart and without losing chat state.
- Telemetry consumer: reads the shared-memory ring, decimates for `/api/live`, indexes trace files, computes run aggregates (spec 6.2/6.3), serves `/api/runs/{id}/frames` ranges and `/api/analytics/*`. Replay endpoint.
- System, settings, prompts endpoints; context-mode switch.
- Vision input on user messages, counted against the context budget.

**Exit:** all non-RAG endpoints in 7.3 implemented and covered by integration tests; cancellation and restart tests pass with the real engine.

**Status (2026-12-09):** the eight decisions previewed (cancel on disconnect, mode switch only upward, 1024 image tokens / 8 per chat, GGUF sampler defaults, 409 busy chat, Tier C deferred, `/api/images/{id}`, `--tier-b`) accepted [decision 2026-12-09]. **Done.** All exit criteria met with Drogon 1.9.14: 12 HTTP integration cases cover every non-RAG endpoint of 7.3; with the real server and engines over HTTP, cancel closes the stream in 27 ms and `kill -9` on the engine to the next answer takes 6 s. 193 unit+db tests pass 3×, clean under ASan/UBSan. Report: `docs/reports/m2.1-serving-core.md`.

### M2.2 Agent loop and tools

- Native tool-call format, schema-constrained sampling (engine grammar), max 8 rounds, every round streamed.
- Context budgeting at 64K (system+tools ≤ 3K, retrieved ≤ 12K, output 8K) and history summarisation into a pinned message.
- Reasoning-effort policy per spec 8.3.
- `web_search` / `web_fetch` behind a thin provider interface (close the endpoint/limits [verify]); disabled without a key.
- `table_query` — scope per open item P2-a. **[decision 2026-12-09]** Spec plan, split: CSV and Markdown tables in a per-project PostgreSQL schema, read-only role, statement timeout. M2.2 builds the sandbox, the tool and CSV upload; M2.3 adds Markdown tables from ingest.
- P2-c closed **[decision 2026-12-09]**: Ollama `POST https://ollama.com/api/web_search` `{query, max_results ≤ 10}` → `results[{title,url,content}]`; `POST /api/web_fetch` `{url}` → `{title,content,links}`; Bearer key. No published rate limits: Doli caps result size and backs off on 429.

**Status (2026-12-09):** done. Agent loop with native tool calls on the reused prefix, server-side argument validation, 8-round limit, tool results and every round streamed and stored; budget and pinned-summary history; effort policy; `web_search`/`web_fetch` (libcurl); `table_query` sandbox and CSV upload; projects CRUD (missed in M2.1). 15 unit, 10 db, 2 new gpu tests; clean under ASan/UBSan. Real model: one valid native tool call, 0 grammar violations, round 2 reuses all of round 1 (TTFT 172 ms), two rolling summaries keep the facts. Report: `docs/reports/m2.2-agent-loop.md`.

### M2.3 Aux engine role and retrieval (spec phase 6)

- The aux engine role (`graph/qwen3`, `--role=aux`) is built in Phase 1 (M1.6); this milestone uses it over IPC.
- Ingest: `.md`/`.mdx` (MDX stripping), cmark-gfm heading tree, front matter, chunking (512 / 64 overlap, no mid-block splits), content-hash incremental re-index, single-transaction writes.
- Query: dense HNSW top 40 + full-text top 40 → RRF keep 30 → rerank keep 8 → citation ids. Retrieval runs before the generation slot is taken.
- Project scoping strategy for HNSW/GIN indexes (spec 7.7, decided here).
- Document tools: `rag_search`, `doc_outline`, `doc_read`, `doc_grep`.
- Projects, documents and search-debug endpoints.

**Status (2026-12-11):** done; decisions 2–8 accepted as recommended, decision 1 revised [decision 2026-12-11]: upgrade the host's pgvector to 0.8+ (`deploy/upgrade-pgvector.sh`, pgvector alone from PGDG; TheLife and the other Docker PostgreSQL servers are unaffected) and keep one global HNSW index with iterative scans; the server picks the scheme from the installed version, so per-project partial indexes remain the fallback on 0.6. On the repo's own docs: 2,047–2,138 chunk tokens/s ingest; 5 of 5 expected sections in the top 4; end-to-end answers cited correctly. 216 unit+db tests pass 3×, clean under ASan/UBSan; real aux and GPU tests pass. Report: `docs/reports/m2.3-retrieval.md`.

### M2.4 Doli behaviour and evaluation

- Persona system prompt, tool descriptions and summarisation prompt as `prompt_versions` rows; run records the version.
- Evaluation set and reference project in `eval/`: retrieval with expected citations, tool use, formatting, refusal-to-guess.
- Eval runner storing `eval_results` per engine build and prompt version; 8-bit vs FP16 KV quality A/B (spec risk table).
- Minimal chat page (spec section 10 note): a single static HTML file served by the server for daily use and manual testing. Deliberately not part of the React app; deleted when Phase 3 lands.

**Status (2026-12-11):** done; decisions 1–9 accepted as recommended [decision 2026-12-11] (gate thresholds below; harder cases added and compared, see the report). Evaluation set: 8 reference documents, 37 cases (retrieval, tool use, formatting, refusal, multi-document, needles up to 124K tokens); 64k FP16, 64k 8-bit and 128k all pass every case. A chunker bug (tables inside list items) found and fixed. pgvector 1.0.0 in use (global HNSW index with iterative scans). 239 unit+db tests pass 3×, clean under ASan/UBSan; real-model tests pass. Report: `docs/reports/m2.4-doli-eval.md`.

### M2.5 Hand-off

- Write and freeze `docs/contracts/openapi.yaml` and `docs/contracts/sse.md`; generate a typed client stub to prove the schema is complete.
- Recorded SSE fixtures (chat stream, live feed) and sample frame-range files for frontend development without the GPU.

**Status (2026-12-11):** done, decisions pending. OpenAPI (48 operations) and `sse.md` frozen, checked against the server by `test_api_contract` and against the real engines by `test_fixtures_engine`; TypeScript stub type-checks. Fixtures in `docs/contracts/fixtures/`. Latency report and the DB restart and cancel storm tests done (gate items 3 and 4); the DB restart test found and fixed three bugs (no database timeout, stale connections after a restart, test client EINTR). 243 unit+db tests pass 3×, 80 gpu/cpu-model tests pass. Report: `docs/reports/m2.5-hand-off.md`.

### Phase 2 gate (merge to `main`)

1. All `unit`, `db` and integration tests pass; every 7.3 endpoint has at least one integration test.
2. Retrieval evaluation passes agreed thresholds; project chats cite correctly. **[decision 2026-12-11]** Thresholds: overall pass ≥ 90%, retrieval category ≥ 90%, expected document cited ≥ 90%, citation precision ≥ 0.90, refusal cases 100%, tool-call validity 100%, no grammar violations.
3. Latency report: retrieval breakdown (embed/search/rerank), queue wait, TTFT through the API vs engine-direct.
4. Failure tests: engine kill mid-generation, DB restart, cancel storm.
5. Contracts frozen; fixtures committed.

---

## Phase 3 — Frontend build

**Branch:** `phase-3/frontend` (cut from `main` after Phase 2 merges) · **Spec phases:** 7, 8 · **Directories:** `web/`, `deploy/`, `docs/`

Goal: the React/TypeScript interface in spec section 9, served by `doli-server`, followed by whole-system hardening.

**Status (2026-12-11):** started. Branch `phase-3/frontend` was cut from `phase-2/platform` at `fc557de`, because the Phase 2 PR to `main` has not been opened yet. The Phase 2 merge will bring the same commits, so the branch can be rebased onto `main` after it without conflicts. The app's contract guide is `docs/contracts/frontend.md`: endpoints for each screen, how the streams are read, polling, error codes and mock mode. The guide applies M2.5 decisions 1 (additive changes only), 3 (health stays 200 when degraded), 4 (fixtures committed) and 5 (the stub is deleted at M3.0) as proposed, and they still need the user's confirmation. M2.5 decision 2 (reranker candidates) is still open. It changes latency, not the contract.

### M3.0 App shell and design system

- Vite + React 18 + TS, TanStack Query, Zustand, React Router; API client generated from `openapi.yaml`.
- Theme tokens from spec 9.2; RGB spectrum motion only on processing states; `prefers-reduced-motion` handling.
- Mock mode driven by the Phase 2 SSE fixtures so UI work does not need the GPUs.
- Vitest + Testing Library for components; Playwright for flows against a running server.

**Status (2026-12-11):** done. `web/` has Vite 8, React 19 (the spec says 18+), TanStack Query 5, Zustand 5, React Router 7 and TypeScript 5.9 (strict, `exactOptionalPropertyTypes`). The client is generated from `openapi.yaml`, and the M2.5 `ts-client` stub is removed. The shell has navigation for every spec 9.3 screen, a status dock (database, engines, TPS, mode) and an outage banner. Theme tokens and the spectrum classes are in `web/src/theme/`, with `prefers-reduced-motion` handled, and the `/design` page shows them. Mock mode (`npm run dev:mock`) serves the fixtures, and a test checks every mock answer against the contract. Vitest: 41 tests. Playwright: 3 flows in mock mode. CTest `contract_web_client` replaces `contract_ts_client`. **[decision 2026-12-11]** The product name is "Doli.cpp" (P3-b), React 19 is accepted, and M2.5 decisions 1, 3, 4 and 5 are confirmed as proposed. Report: `docs/reports/m3.0-app-shell.md`.

### M3.1 Chat

Chat list (ad hoc and project), streamed messages, collapsible reasoning, tool-call cards, citation chips → source chunk, image attach, context-mode / effort / web-search controls, live TPS and context meter, queue state, cancel.

**Status (2026-12-11):** done, in mock mode; still to be checked against the real server (`npm run e2e:server`). A single turn model (`web/src/chat/turn.ts`) is built the same way from stored messages and from stream events, and a test proves the two agree on the recorded fixtures. Streams live in a store that outlives navigation. Cancel goes through `POST /api/generation/cancel` and falls back to aborting the connection. The citation panel shows the passage's lines in their document. Vitest: 51 tests. Playwright: 8 flows, stable over 3 runs. Report: `docs/reports/m3.1-chat.md`. Run figures for older turns are left to the Runs screen (M3.3), as the report proposed (the user went ahead without changing it).

### M3.2 Projects and Library

Project CRUD, drag-and-drop folder upload, ingest progress and status, re-index, chunk browser; document viewer with rendered Markdown, outline, chunk-boundary overlay, retrieval debugger (dense/sparse/fused/reranked side by side).

**Status (2026-12-11):** done, in mock mode. Projects: create, rename and delete; folder drag and drop (walking folders), filtered and batched under the server's limits; indexing progress polled until done; re-index; CSV tables with preview. Library: document tree; viewer with rendered and source views, an outline, a chunk-boundary overlay (a rehype plugin keeps file line numbers) and a chunk browser; `?lines=` links from citations; and a retrieval debugger with four ranked columns, timings and the model's context block. The Playwright flows now find their ids through the API and run against a real server (`npm run e2e:server`). Screens load lazily. Vitest: 59 tests. Playwright: 12 flows, stable over 3 runs. Report: `docs/reports/m3.2-projects-library.md`.

### M3.3 System, Settings, Runs

Placement plan per tier, device memory bars, temperatures, engine state, restart and mode switch; sampler defaults, telemetry rate, web search key, prompt versions with diff and activate, evaluation results; run list, run detail with token timeline and replay.

**Status (2026-12-11):** done, in mock mode. System: live device memory, temperature, utilisation and power (from `/api/live`), engines with restart, the context-mode switch, the placement plan per tier with each card's memory split and a layer map, the queue and telemetry. Settings: every server setting with its range, sending only what changed and saying what a save sets off (mode switch, engine restart); a write-only web search key; prompt versions with a line diff, new versions and activate; evaluation runs with up to 4 configurations, progress, cancel, a per-configuration summary and per-case results. Runs: a list with filters; run detail with timings, a canvas token timeline (stage times per token), per-token routing (48 visits × 128 experts), the run's aggregates and replay. Frames are decoded in a Web Worker. Vitest: 81 tests. Playwright: 19 flows, stable over 3 runs. Report: `docs/reports/m3.3-system-settings-runs.md`.

### M3.4 WebGL dashboard

- Pick regl vs three.js (open item P3-a) with a small spike on the routing grid.
- Six views from spec 9.4; binary frame decoding in a Web Worker; live views on the decimated SSE feed.
- Performance test: 60 fps on the routing grid during live decode.

**Status (2026-12-11):** done, in mock mode. **[decision 2026-12-11] P3-a: regl** (2.1.1), from the spike below. The six views of spec 9.4 sit on one page, and each takes either the live feed or a stored run as its source:
- **Routing grid:** live with decay, history heat map by token class, and playback of a run.
- **Expert graph:** per layer visit, force layout.
- **Loop view:** Tier B tokens over time, plus means.
- **Token timeline:** stacked by device in execution order, with accepted drafts and spill.
- **Throughput:** per run over time, by context mode, with the stage breakdown.
- **Memory:** plan per card with the live level, KV growth and spill.

Live frames feed a rolling window in the same columnar form as stored frames; stored frames are decoded in the M3.3 Web Worker. Performance test: the routing grid holds 60–61 fps during the live feed in headless Chromium on SwiftShader; to be confirmed on the real GPUs with the fps readout. Vitest: 90 tests. Playwright: 23 flows, stable over 3 runs. Report: `docs/reports/m3.4-dashboard.md`.

### M3.5 Hardening and packaging (spec phase 8)

- 8-hour soak (mixed chat, RAG, replay, mode switches) with no memory leak in engine, server or browser.
- Failure injection: engine crash, GPU reset, DB loss, oversize upload.
- Static build served by `doli-server`; remove the minimal chat page.
- Documented install on a clean Ubuntu 24.04.
- **Added [decision 2026-12-11]: storage growth.** Run records grow about 2 KB per generated token with no limit (measured in the soak: tens of GB a year in heavy use). Keep run records 7 days (`run_retention_days`), delete a chat's runs with it (migration 0006), show disk use on the System screen. Options not taken: trace compression.

**Status (2026-12-12):** done; decisions 1–6 settled [decision 2026-12-12]; not committed (the user commits M3.5).
- `doli-server` serves the web build (SPA fallback, cache and security headers), and the minimal chat page is removed. Installation is in `deploy/install.md`, checked end to end in a fresh Ubuntu 24.04 container by `deploy/check-install.sh` (passed).
- Failure injection covers engine crash, CUDA fault (new injection hook), database loss and late start (fixed: the server now waits for PostgreSQL), oversize and hostile uploads, the aux engine killed mid-indexing, and a missing screen chunk.
- The 8-hour soak found two faults, both fixed: server memory kept by glibc's arenas (3.7 GB, not a leak), and control-token text in content becoming control tokens (`tok::encode_chat`). A 3-hour confirmation soak of the fixed build is flat with no failed action. Also fixed: a spurious `chat_busy` right after `done`.
- Run records are kept 7 days, a chat's runs are deleted with it, and disk use is on the System screen.
- Tests: unit 174, db 78 (3×), cpu-model 30, gpu 52, Vitest 93, Playwright 36 (3×) and a 12-screen sweep against the served build.
- Report: `docs/reports/m3.5-hardening.md`.
- **[decision 2026-12-12]** The 3-hour confirmation soak stands for M3.5. The full 8-hour soak (a Phase 3 gate item) is deferred until after the next iteration, which adds one more model option (expected by about 2026-12-26), and will run on that build.
- **[decision 2026-12-12]** Report decisions 2–5 accepted as recommended:
  - content that spells a control token is encoded as text;
  - the GPU tier records fixtures into the build tree (`DOLI_FIXTURES_DIR` to refresh the committed set);
  - the install check is rerun on the final tree before the Phase 3 merge, with the 8-hour soak;
  - the injected CUDA fault stands in for a real GPU reset.

### Phase 3 gate (merge to `main`)

Feature-complete against spec section 9; Playwright flows pass; 60 fps routing grid; 8-hour soak clean; install doc verified.

---

## Open items to resolve, by phase

| Id | Phase | Item | Source |
|---|---|---|---|
| P1-a | 1 (M1.0) | ~~CUDA toolkit version~~ **Resolved 2026-11-27: 12.8** (installed 12.8.61); spec sections 10 and 12 corrected | Spec inconsistency |
| P1-b | 1 (M1.0) | ~~All [verify] items in spec section 3~~ **Resolved 2026-11-27** from the GGUF metadata; see spec 3.1 | Spec 3 |
| P1-c | 1 (M1.3) | ~~Hop payload size core → suffix~~ **Resolved 2026-12-02:** 27,648 bytes per token core → suffix (hidden state and the two core blocks), 18,432 prefix → core | Spec 5.3 |
| P1-d | 1 (M1.3) | ~~Embedding table in host RAM by default~~ **Resolved 2026-12-02:** yes; rows are gathered on the CPU (about 2 µs per token) | Spec 13.4 |
| P1-e | 1 (before M1.4) | ~~Source of the MTP drafter weights~~ **Resolved 2026-12-02:** mainline DSpark drafter from `unsloth/Inkling-2-Mini-GGUF`; see `deploy/models.md` | M1.0 inventory |
| P1-f | 1 (before M1.6) | ~~Source of the vision tower weights~~ **Resolved 2026-12-02:** `mmproj-F16.gguf` from the same repo; see `deploy/models.md` | M1.0 inventory |
| P1-g | 1 (M1.2) | ~~NVFP4 decode speed on sm_70~~ **Resolved 2026-12-02:** same bandwidth fraction as sm_86 (46% vs 48% of copy). Suffix costs 3.3 ms/token at 64K against 15.9 ms for the core; the suffix stays on the Titan V | M1.0 inventory |
| P2-a | 2 (M2.2) | `table_query` scope — closed 2026-12-09 | Spec 13.1 |
| P2-b | 1 (M1.6) | Qwen3-Embedding instruction prefix — closed in M1.6 (documents plain, queries `Instruct: …\nQuery: …`) | Spec 7.4 |
| P2-c | 2 (M2.2) | Web search endpoint and limits — closed 2026-12-09 | Spec 7.5 |
| P2-d | 2 (M2.3) | Project-scoped index strategy — closed 2026-12-11: one HNSW index with iterative scans (pgvector 0.8+), per-project partial indexes on 0.6; one GIN index | Spec 7.7 |
| P3-a | 3 (M3.4) | ~~WebGL library: regl or three.js~~ **Resolved 2026-12-11: regl 2.1.1**, from the M3.4 spike (same grid: 40 KB vs 130 KB gzip, 0.06 vs 0.10 ms of JS per frame; see the M3.4 report) | Spec 13.3 |
| P3-b | 3 (M3.0) | ~~Product name on the interface~~ **Resolved 2026-12-11: "Doli.cpp"** (`web/src/brand.ts`) | Spec 13.5 |
| — | after 3 | KV snapshots to disk | Spec 5.8, 13.2 (deferred) |
| P3-c | after 3 (server) | **API gaps found while building the app [decision 2026-12-11]: noted, to be sorted later by the user.** All are additive. (1) No detokenizer: run frames carry token ids only, so the token timeline cannot show text; e.g. `POST /api/tokenize/decode {ids}` → pieces. (2) Built-in prompt texts not exposed: with no active `persona`/`tools`/`summary` version the app cannot show or diff the text in use; e.g. `GET /api/prompts/builtin`. (3) `GET /api/runs` has no `total` (the app pages with "Load more"). (4) No search over chats or messages, and no ad hoc filter on `GET /api/chats` (the app filters loaded pages). (5) Stored messages carry no turn statistics (the app links to the run). (6) Ingest, evaluation and queue progress are polled, not pushed. (7) `GET /api/analytics/coactivation` has no token-class filter (spec 9.4 asks for one; `experts` has classes). (8) `RunSummary` has no prefill timing, so the Throughput view shows prompt tokens ÷ TTFT, a lower bound. (9) Not an API gap, for the engine: the recorded throughput analytics show a **negative** mean edge → core hand-off (−0.13 ms over 1,360 tokens), beyond the ±10 µs clock calibration; worth checking the offset calibration. The app works around each one today | `docs/contracts/frontend.md` §8; reports M3.1, M3.3 |

## Placement decisions made in this plan

- **Aux engine role (Qwen3 embedding/reranker) is in Phase 1** (M1.6) [decision 2026-12-08], so all engine code is done before Phase 2. Originally planned for M2.3.
- **Telemetry is split:** capture, shared memory and trace files are Phase 1 (they affect decode speed); aggregation, analytics endpoints and replay orchestration are Phase 2.
- **Vision encoder is Phase 1** (engine), vision input handling in the API is Phase 2.
- **The minimal chat page lives in Phase 2** as a throw-away static file, so the system is usable daily before the React app exists without pulling frontend work forward.
- **Hardening (spec phase 8) is spread:** engine soak in Phase 1, failure tests in Phase 2, full-system soak and packaging in Phase 3.
