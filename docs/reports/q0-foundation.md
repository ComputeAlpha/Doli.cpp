# Q0 report: Qwen4 foundation

Branch `engine-build/qwen4`, 2026-12-17. Spec: `docs/qwen4_spec.md` 14 (Q0 row), 3, 8.4, 9.2, 10. Nothing is committed; the changes are in the working tree for review.

## Exit criteria

| Criterion | Result |
|---|---|
| Fetch files | Done. ggml-org Q4_K_M, merged into **one file** (decision 1); ggml-org MTP sidecars Q8_0 and Q4_0; Unsloth's F16 mmproj. SHA-256 of every download matches the repo; the merged file is `2cf10795…f337` |
| `doli-inventory` | Reads the Qwen4 file, the MTP sidecar and the mmproj. New categories (n-gram, MTP, shared expert, hyper-connection, linear attention, indexer), per-layer attention kind (gdn / qsa), and a derived section for hybrid models. Inkling's output is unchanged |
| Pin an oracle build | llama.cpp **b13415**, the release's prebuilt CUDA 12.8 binaries (SHA-256 checked against the release), in `~/llama.cpp-qwen4-bin`. Recorded in `deploy/models.md`. Inkling keeps b12779 |
| Tuned llama.cpp baseline, both cards | Measured at empty, 32K, 128K and 256K, decode and prefill (table below) |
| Expert-usage capture | `bench/oracle/expert_usage.cpp` over the new Qwen4 prompt set; results below; counts in `bench/calibration/qwen4-usage-llamacpp-b13415.json` |
| Lift the session interfaces (5.1) | `Session` and `DecodeSession` were lifted in H0; Q0 adds snapshot and restore to `DecodeSession` (8.2), unsupported by default. The engine names the architecture it refuses (exit 3) |
| Every [verify] in 3, 8.4, 9.2, 10 resolved | Done; the spec is updated in place (section 3 rewritten, items in 5.1, 5.2, 6.1, 6.4, 6.5, 8.4, 9.2, 10, open decision 1). The remaining [verify] marks belong to 4, 9.3 and 17 (server, V0, hardware) |
| Inkling regression | All tests pass, one timing check flaky under the neighbour's load; `doli-bench` identical to H0 back to back |

## The file

ggml-org's Q4_K_M, merged with `llama-gguf-split --merge` into `~/models/qwen4/Qwen4-35B-A3B-Q4_K_M.gguf` (32.9 GB, 882 tensors). Measured sizes (MiB):

| Part | Type | Size |
|---|---|---|
| Routed experts, 40 layers × 256 | Q4_K | 17,280 (432 per layer, 1.69 per expert) |
| Attention, GDN, shared experts, router, hyper-connections, n-gram projections | Q8_0, BF16, F32 | 2,066 |
| LM head | Q8_0 | 515 |
| Token embeddings | Q8_0 | 515 |
| N-gram table | **IQ4_NL** | 10,987 |
| **VRAM core** (experts, trunk, head) | | **19,861** (spec estimate 20,440) |

Against Unsloth's `UD-Q4_K_M` (two files, imatrix, experts in Q4_K/IQ4_XS/Q5_K/Q6_K at 19.3 GiB): see decision 1.

## llama.cpp baseline (the floor for spec 13)

b13415, both cards (default layer split), flash attention, Q8_0 K/V, single run per depth point (`-r 1`; `-r 2` at depth 0). `NC`/`NL` = layers whose routed experts are moved to the CPU: the first `NC` layers (`-ncmoe`, they sit on the 3080 Ti) and the last `NL` (with `-ot`, on the Titan V). Each depth uses the smallest move that fits.

| Context depth | Placement | Decode tg64, tok/s | Prefill pp512 at that depth, tok/s |
|---|---|---|---|
| 0 | NC 0 | **92.9** | — |
| 0 | NC 1 | 89.7 | **2,488** (pp4096 with NC 2: **2,941**) |
| 32K | NC 1 | **77.4** | **1,686** |
| 128K | NC 3, NL 2 | **60.7** | **902** |
| 256K | NC 7, NL 5, ubatch 512 | 45.8 | **466** |
| 256K | NC 5, NL 4, ubatch 128 | **47.3** | 363 |

Findings:

- **The floor is high at short context.** With the whole model in VRAM, llama.cpp decodes at 93 tok/s, above the spec's 70–90 tok/s expectation for Doli at 256K. It falls with depth, to 47 tok/s at 256K, because the K/V rows (Q8_0, 2.7 GiB at 256K) plus llama.cpp's per-token indexer slots and selection buffers push 9–12 layers' experts out to the CPU, whole layers at a time. That is the gap Doli's plan targets: per-expert placement, NVFP4 rows, pooled indexer keys only.
- **llama.cpp cannot be tuned past one card at a time.** `-ncmoe` only moves the first layers' experts, which are all on the 3080 Ti; the Titan V runs out at 128K whatever its value. Moving the last layers' experts with `-ot` is needed. The 256K failures were runtime allocations during the fill, not set-up: the selection buffers grow with context × ubatch (llama.cpp's own code marks them "large compute buffer").
- **Prefill.** 2,941 tok/s cold at 4K, falling to 466 tok/s at 256K depth. The spec's prefill target (≥ 1,200 tok/s at any fill up to 256K) is above llama.cpp from about 100K on.
- The 1M mode was not measured with llama.cpp: it does not fit on these cards.
- The Titan V runs the prebuilt binaries through PTX JIT (`compute_70`; native code is for sm_86, 89 and 120 only). The PTX fixes the arithmetic, so results are those of a native build; the first start takes longer while the driver caches the kernels (`CUDA_CACHE_MAXSIZE` raised to 4 GiB).

The spec 13 floor row now has numbers: decode at 256K **47.3 tok/s**, prefill at 256K **466 tok/s**, decode at 32K 77.4, cold prefill 2,941 tok/s.

## Expert usage

`bench/oracle/expert_usage.cpp` ran the 16 Qwen4 prompts on llama.cpp b13415 (CPU, greedy): 61,121 prefill tokens (59,324 of them in the two long-document cases) and 1,838 generated tokens. It counts the 8 routed experts every layer selects, per token, per prompt; `bench/oracle/usage_report.py` summarises. Counts: `bench/calibration/qwen4-usage-llamacpp-b13415.json`.

The question (spec 6.3 and the first risk in 15): if each layer keeps its most used experts in VRAM, what share of decode accesses still lands on a cold expert? "Held-out" ranks on 15 prompts and scores the 16th, for each prompt in turn; "in-sample" ranks and scores on the same prompts and is optimistic.

Share of decode accesses on cold experts, all 40 layers:

| Resident | Uniform | Ranked by prompt tokens, held-out | **Ranked by generated tokens, held-out** | Same, in-sample |
|---|---|---|---|---|
| 50% | 50.0% | 52.0% | **25.5%** | 13.0% |
| 60% | 40.0% | 42.6% | **17.2%** | 7.5% |
| 70% | 30.0% | 33.3% | **10.5%** | 3.8% |
| 75% | 25.0% | 28.6% | **7.9%** | 2.4% |
| 80% | 20.0% | 23.1% | **5.4%** | 1.4% |
| 90% | 10.0% | 12.3% | **1.9%** | 0.2% |

Findings:

- **Generated tokens route differently from prompt tokens.** A ranking built from prompt tokens predicts decode routing no better than chance; one built from other prompts' generated tokens cuts the cold share to about a third of uniform at 70–80% resident. Per layer the routing is broad (exp-entropy 90 to 189 effective experts of 256, median 151), but the experts that generation favours are consistent across prompts.
- **Consequence for the plan.** On the 3080 Ti's layers (16–39), at about 60% resident (spec 6.6's plan), 17.3% of decode accesses are cold, against 40% uniform: about 33 CPU expert evaluations per token instead of 81, roughly 56 MiB of weights, 1–2 ms on the CPU **[estimate]**. Spec 6.3 is updated.
- **Calibration must count generated tokens.** `doli-calibrate --usage` and the server's re-ranking (6.2) rank on decode tokens; prefill counts are kept for prefill planning only.
- **The sample is small.** 1,838 generated tokens, mostly English chat, code and reasoning; the in-sample/held-out gap shows the ranking is still noisy. Q3 repeats this with Doli's own frames over a longer, more varied run, including agent sessions.

## Model facts that changed the spec

| Spec said | Files and oracle say | Consequence |
|---|---|---|
| N-gram table Q5_0, 13.11 GiB | IQ4_NL, 10.73 GiB, in both publishers' Q4_K_M | 2.4 GiB less host RAM; the CPU gather dequantises IQ4_NL (4 blocks of 18 bytes per row) |
| Model trained for an NVFP4 KV cache, FP8 indexer keys | Not in the model card or the configuration | The NVFP4 A/B (6.4) is a real quality gate; 8-bit rows are the fallback |
| MTP: shares the main embedding and head? | Yes (`mtp_use_dedicated_embeddings = false`); the sidecar's copies are byte-identical to the main file's | The drafter is the 873 MiB block (Q8_0), not 1,230 MiB. It is a QSA layer, so it needs its own cache (152 MiB at 256K, NVFP4) |
| MTP: 3 draft tokens | Updated by Qwen on 2026-12-07; Unsloth measured mean accepted length 2.5 → 3.1 at 3 draft tokens | Longer drafts may now pay; measured in Q5 |
| N-gram read at layer 2 | Layer 1, 0-based (the card counts from 1); 16 rows per token; hash fully specified in llama.cpp | Spec 6.5 states the hash |
| Residual: gated reads over four branches | Hyper-connections: 4 streams, rank-256 bottleneck, sigmoid gates, 2·sigmoid scatter weights; the final mixer replaces the output norm | The card-to-card hand-off is 8,192 values per token |
| GDN as Qwen3-Next | Same, except a **sigmoid** output gate (not SiLU) | Kernel detail for Q2 |
| Positions | Interleaved M-RoPE on 64 of 256 dimensions, sections 11/11/10, base 10^7 | Also applied to the indexer's queries and pooled keys |
| Tokenizer | `qwen4` = Qwen3.5 split pattern (combining marks in letter runs) plus ignore_merges | Two changes to Doli's Qwen2 splitter in Q1 |
| Chat format | ChatML; effort `xhigh/high/low/off` in a leading system turn; `<think>` always opened; reasoning kept in history; Qwen3-Coder XML tool calls | Spec 9.2 written out; prompt set `eval/engine_prompts/qwen4/` |
| Vision | `qwen3vl_merger`: 27 layers, width 1,152, learned 48 × 48 positions plus 2D RoPE, 2 × 2 merge, no deepstack | Same family as Inkling's encoder; 32 × 32 pixels per image token |

## What was built

| Area | Files | Notes |
|---|---|---|
| Inventory | `engine/tools/doli_inventory.cpp` | Hybrid models (attention kind per layer, MTP role, derived sizes), clip files (`clip.vision.block_count`, `v.blk.N` layers) |
| Interfaces | `engine/graph/decode_session.h` | `DecodeSession::Snapshot`, `snapshot()` (null when unsupported), `restore()` |
| Engine | `engine/tools/doli_engine.cpp` | A non-Inkling file fails to load with "architecture 'qwen4exp' is not supported by this build", exit 3, as spec 4 asks |
| Oracle | `bench/oracle/expert_usage.cpp`, `bench/oracle/usage_report.py`, `bench/oracle/render_prompts.py`; `capture.py` passes `enable_thinking` when a case sets it | The usage tool hooks llama.cpp's eval callback on `ffn_moe_topk-<layer>` and counts prefill and decode separately, per prompt |
| Prompts | `eval/engine_prompts/qwen4/prompts.jsonl` | Inkling's 13 cases with Qwen4's efforts (`off` cases set `enable_thinking: false`, which llama-server otherwise contradicts), plus `agent_read_edit`, `agent_run_tests` and `chat_code_long` for coding-agent traffic |
| Docs | `docs/qwen4_spec.md`, `deploy/models.md` | Section 3 rewritten; [verify] items resolved; files and oracle recorded |

## Inkling regression

- **Tests:** the full release suite. Run with `-j4`, 19 GPU tests failed for want of VRAM (parallel GPU tests; my mistake, not a regression); run serially, 18 of them pass. The remaining one, `InklingEngine.TelemetryFramesAreFilledAndHarmless`, checks that a card-to-card hop takes under 1 ms; it measured 2.2–2.4 ms in 2 of 4 runs while the Titan V's neighbour held it at 90% load, and passed in the other 2. Nothing in Q0 touches the CUDA path.
- **Speed**, back to back against H0 (bb0b69d, built from `git archive`), alternating, two rounds, 64k mode:

| | H0, tok/s | Q0, tok/s |
|---|---|---|
| decode, fill 0 | 75.9, 75.8 | 75.8, 76.3 |
| decode, fill 32,768 | 66.2, 65.8 | 66.4, 66.3 |
| decode, fill 60,000 | 61.8, 61.9 | 61.8, 62.0 |
| prefill 4,096 | 2,267, 2,286 | 2,308, 2,289 |

## Decisions for the owner

1. **Model file: ggml-org Q4_K_M merged into one file** (taken, spec 3.1, open decision 1 closed). Neither publisher ships Q4_K_M as one file any more: ggml-org splits by size into 3 shards, Unsloth into 2 (the model, and the n-gram table alone). Merging ggml-org's loses nothing. Two files would bring one benefit, swapping the n-gram table for a more precise one (Q8_0 table: relative error 0.005 against IQ4_NL's 0.076, for 10 GB more RAM); Doli can offer that later as an override flag without two files. Unsloth's imatrix-tuned experts are 2.4 GiB larger and need an IQ4_XS kernel; they are the fallback if Q1's comparison shows a quality gap.
2. **Oracle: prebuilt b13415 binaries** instead of a local build. GitHub's git endpoint failed every transfer on this link today (five clone attempts, a tarball); the release CDN resumed. A local build from source can replace it when the link allows; nothing depends on the difference.
3. **The spec 13 floor at 256K is 47.3 tok/s decode and 466 tok/s prefill** (above). The spec's 70–90 tok/s expectation for Doli at 256K stands; at short context llama.cpp's 93 tok/s means Doli's `64k` mode must beat a model that fits entirely in VRAM, which per-expert placement cannot help with.
4. **NVFP4 K/V is now a quality gate**, not an assumption (spec 6.4).
5. **Expert ranking uses generated tokens** (spec 6.2 amended): prompt-token routing does not predict decode routing, generated-token routing does (7.9% cold at 75% resident, held out).
6. **The prompt set's "32K" passkey is 44K tokens under Qwen4's tokenizer** (and the 8K case 14.9K): the repo's spec file has grown. Kept as is, since 64k mode holds it; renaming the cases is a choice for Q1.

## Next

Q1, the CPU reference: tokenizer (Qwen3.5 split, ignore_merges), chat render, the full `qwen4` forward pass on AVX-512 (GDN, QSA with the indexer, n-gram path, hyper-connections, MoE), FP16 K/V, matched against the oracle on this prompt set.
