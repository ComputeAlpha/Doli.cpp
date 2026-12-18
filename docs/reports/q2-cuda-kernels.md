# Q2 report: Qwen4 CUDA kernels

Branch `engine-build/qwen4`, on top of Q1 (f431ba8); uncommitted. Spec: `docs/qwen4_spec.md` 5.2, 14 (Q2).

## Exit criteria

| Criterion | Result |
|---|---|
| Each kernel matches the CPU | **Met.** `test_qwen4_cuda`: hyper-connections, GDN (conv, L2 norm, delta rule, gated norm, over three chunks), QSA (prep, cache stores, pooled keys, block selection with scores deciding, attention, over four chunks), router and shared-expert gate, n-gram path, Q4_K weights and the split-activation GEMM, on both cards. Q4_K also in `test_cuda_kernels` (decode, mat-vec, GEMM, MoE block) |
| End-to-end on each card matches the CPU reference (main 5.9 bands) | **Met on the Titan V for every case; on the 3080 Ti for 15 of 16 cases.** The exception (`chat_multiturn`, likely 0.915) is a router tie: two experts' logits 4·10⁻⁶ apart (below). Pooled over 704 steps: likely mean 0.006 / 0.001, plausible mean 0.023 / 0.004, no decisive flips. Long cases pass on both cards, the 44K passkey on the 3080 Ti. **Requires decision 1** (split activations) and **decision 2** (how a tie is judged) |
| Reduced configuration on each card alone, experts spilled through T2 | **Met.** 3080 Ti: 8.8–10.1 GiB of weights on the device and the experts of the last 22–25 layers (9.3–10.5 GiB) in mapped pinned host memory, depending on the free memory at start and the session size. Titan V (beside the embedder): 9.3 GiB on the device, the experts of 24 layers in host memory. Spill is bit-exact (`ExpertSpillIsExact`) |

## What was built

- **Kernels**, `backend/cuda/hybrid.{h,cu}`, one function per step of the CPU reference, each documented with the arithmetic it must reproduce:
  - Hyper-connections: `hc_norm` (per-stream gamma), `hc_lowrank` (1/HC, inject, SiLU), `hc_mix_out`, `hc_combine`, `hc_broadcast`. The two bottleneck GEMMs go through `mat_mul`.
  - Gated DeltaNet: `gdn_conv` (with its history), `l2_norm_heads`, `gdn_recurrence` (one block per value head, the 128×128 state row in registers, sequential over the chunk), `gdn_gate_norm`.
  - QSA: `qsa_prep` (RMS norm and interleaved M-RoPE of query, key and indexer heads; angles by repeated float multiplication, as ggml), `store_f16_rows`, `idx_pool` (pooled block keys), `idx_select` (scores, an 8-bit radix select of the top 512 blocks, ties to the earlier block, compacted in block order, then the query's partial block), `qsa_attention` (one block per query and head over up to 2,051 rows, gated).
  - MoE: `router_softmax_topk` (softmax, top 8, lower index on ties, renormalised), `add_sigmoid_gated` (shared expert). The experts reuse `moe_sort`, `mat_mul_experts`, `silu_mul` and `moe_combine`.
  - N-gram path: `ple_gate` and `ple_conv`; hashing and the IQ4_NL row gather stay on the CPU (spec 6.5).
- **Q4_K** in `backend/cuda/quant.cuh` and `matmul.cu`: decode, mat-vec, tensor-core GEMM (weights split into two FP16 parts, as Q5_K).
- **Split activations** (`cuda::Weight::split_x`, default off): see below.
- **`qwen4::CudaModel` and `qwen4::CudaSession`** (`graph/qwen4/cuda_session.{h,cpp}`):
  - The model copies every tensor to one device except the token embedding and n-gram tables (host gather) and the experts of the layers in `host_expert_layers` (mapped pinned memory, T2). `choose_host_experts` spills the last layers first until the rest fits; Q3's per-expert planner replaces it.
  - The session follows the CPU reference step by step: FP16 K/V and indexer keys, f32 GDN state, `ubatch` chunks, logits for the last or every position (the LM head runs 32 rows at a time). It has the same trace hook as the CPU session, so `--dump-dir` and `--dump-inject` work on the GPU.
- **`doli-validate --backend cuda --device N`** for `qwen4exp`: free memory minus the session's reserve decides the spill; `--core-budget-mib` caps it; `DOLI_QWEN4_FP16_ACTIVATIONS` turns the split off for comparison. `--dump-layers` runs on either backend.

## End-to-end agreement with the CPU reference

`doli-validate --reference cpu --steps 64`: the same teacher-forced steps on both backends, judged in the main 5.9 bands (likely ≤ 0.6, plausible ≤ 1.2 per step, plausible mean ≤ 0.3, no decisive flips). Cells: worst likely / worst plausible / mean plausible; ✗ outside the bands.

| Case | Steps | 3080 Ti FP16 | 3080 Ti split | Titan V FP16 | Titan V split |
|---|---:|---|---|---|---|
| agent_read_edit | 64 | 0.167 / 0.615 / 0.081 | 0.086 / 0.421 / 0.040 | 0.122 / 0.602 / 0.064 | 0.086 / 0.421 / 0.040 |
| agent_run_tests | 64 | 0.153 / 0.616 / 0.052 | 0.271 / 0.334 / 0.048 | 0.479 / 0.971 / 0.105 | 0.000 / 0.004 / 0.000 |
| chat_arithmetic | 16 | 0.122 / 0.130 / 0.016 | 0.000 / 0.000 / 0.000 | 0.023 / 0.108 / 0.008 | 0.000 / 0.000 / 0.000 |
| chat_code | 64 | 1.094 / 1.094 / 0.145 ✗ | 0.013 / 0.019 / 0.000 | 0.305 / 0.958 / 0.129 | 0.013 / 0.019 / 0.001 |
| chat_code_long | 64 | 0.228 / 0.330 / 0.035 | 0.000 / 0.001 / 0.000 | 0.223 / 0.457 / 0.044 | 0.000 / 0.000 / 0.000 |
| chat_effort_xhigh | 64 | 0.220 / 0.261 / 0.024 | 0.000 / 0.000 / 0.000 | 0.013 / 0.119 / 0.003 | 0.000 / 0.000 / 0.000 |
| chat_hello | 33 | 1.454 / 1.969 / 0.396 ✗ | 0.000 / 0.000 / 0.000 | 0.023 / 0.053 / 0.007 | 0.000 / 0.000 / 0.000 |
| chat_multilingual | 63 | 0.038 / 0.186 / 0.013 | 0.000 / 0.000 / 0.000 | 0.027 / 0.047 / 0.004 | 0.000 / 0.001 / 0.000 |
| chat_multiturn | 64 | 0.985 / 2.314 / 0.289 ✗ | 0.915 / 1.057 / 0.152 ✗ | 0.798 / 1.351 / 0.313 ✗ | 0.000 / 0.001 / 0.000 |
| chat_reasoning_high | 64 | 0.103 / 0.460 / 0.025 | 0.000 / 0.001 / 0.000 | 0.087 / 0.369 / 0.041 | 0.000 / 0.001 / 0.000 |
| chat_system_persona | 64 | 0.662 / 0.797 / 0.157 ✗ | 0.000 / 0.001 / 0.000 | 0.460 / 1.106 / 0.185 | 0.000 / 0.000 / 0.000 |
| chat_tool_call | 31 | 0.122 / 0.190 / 0.023 | 0.000 / 0.000 / 0.000 | 0.273 / 1.771 / 0.082 ✗ | 0.004 / 0.011 / 0.001 |
| chat_tool_result | 17 | 0.177 / 1.438 / 0.173 ✗ | 0.078 / 0.173 / 0.023 | 0.072 / 0.715 / 0.091 | 0.000 / 0.001 / 0.000 |
| raw_completion | 32 | 0.000 / 0.000 / 0.000 | 0.000 / 0.000 / 0.000 | 0.000 / 0.000 / 0.000 | 0.000 / 0.000 / 0.000 |
| long_spec_8k (14,854 tok) | 64 | | 0.341 / 0.872 / 0.111 | | 0.302 / 0.553 / 0.080 |
| long_passkey_32k (44,470 tok) | 6 | | 0.000 / 0.000 / 0.000, digits identical | | not run (the CPU side takes 8 min a card) |

Pooled over the 704 short-case steps:

| Run | Likely mean / p90 / max | Plausible mean / p90 / max | Flips (near-tie / decisive) |
|---|---|---|---|
| 3080 Ti, FP16 activations | 0.028 / 0.079 / 1.454 | 0.099 / 0.285 / 2.314 | 10 / 1 |
| 3080 Ti, split | 0.006 / 0.004 / 0.915 | 0.023 / 0.046 / 1.057 | 1 / 0 |
| Titan V, FP16 activations | 0.024 / 0.064 / 0.798 | 0.087 / 0.291 / 1.771 | 6 / 0 |
| Titan V, split | 0.001 / 0.000 / 0.086 | 0.004 / 0.000 / 0.421 | 0 / 0 |

For scale: Q1 measured llama.cpp's CPU against its GPU at 0.063 likely mean and 0.204 plausible mean on the same cases.

### Why FP16 activations were not enough

1. **The kernels were right from the start.** A stage-by-stage dump of a 22-token prompt (`--dump-layers --dump-dir`, CPU against GPU) agreed to 3·10⁻⁴ through layer 31 on the 3080 Ti, then jumped at layer 32. There, one token's 8th and 9th router logits are 2·10⁻⁶ apart on the CPU and in the other order on the GPU. On the Titan V the same happened at layer 25 (8.5·10⁻⁵ apart). A flip of one expert changes that token's MoE output by 18–33%, and the following layers carry it on, as in Q1.
2. **The source is the prefill GEMM.** For more than 8 tokens, quantised matmuls run on the tensor cores and round the activations to FP16 (the M1.5 design, chosen for Inkling because splitting "measured no closer to the oracle"). The control: with `--ubatch 8` every matmul takes the f32 mat-vec path, and every failing case agreed to ≤ 0.001 nats on both cards. `raw_completion` (a 7-token prompt) was exact from the start for the same reason. Which cases fail depends on the card: the near-ties fall differently.
3. **Splitting the activations** into a high and a low FP16 part (one more MMA per tile) brought the Titan V to ≤ 0.001 on most cases but left the 3080 Ti outside the bands on three. The unit test showed why: GEMM error 5·10⁻⁶ of the output scale on sm_70 but 1.3·10⁻⁵ on sm_86. Inside an MMA the tensor cores truncate the running sum together with the products, more coarsely on Ampere, and over 128 MMAs a large running sum biases every product it absorbs.
4. **Summing each K block in IEEE f32** (a fresh fragment per 64-wide block, added element-wise to the running sum) gave 4–6·10⁻⁷ on both cards: f32 level, 400× below FP16 rounding (`SplitActivationsReachF32`).
5. **What remains is ties.** On `chat_multiturn` the 3080 Ti's residual agrees with the CPU to 2.7·10⁻⁶ through layer 9 (100× closer than before). At layer 10, token 45's router logits for experts 43 and 25 (8th and 9th) are −4.187599 and −4.187603 on the CPU, and the 3080 Ti's f32-level rounding orders them the other way. Only bit-identical arithmetic decides a tie 4·10⁻⁶ wide. `agent_read_edit` shows the same thing on both cards with identical numbers (0.086 / 0.421): a tie that GPU arithmetic, whatever the card, resolves against the CPU's order.

The flag defaults off: Inkling's GEMMs compile to the same code as before.

## Cost of split activations

Measured three ways, FP16 against split.

| Measure | 3080 Ti | Titan V |
|---|---|---|
| GEMM alone, 512 tokens, weights in VRAM (`qkv_gate` Q8_0 2048→12288 / `ssm_out` 4096→2048 / experts gate 2048→512 / experts down 512→2048) | ×1.74 / ×1.09 / ×1.40 / ×1.36 | ×1.50 / ×1.05 / ×1.58 / ×1.59 |
| GPU kernel time of a 480-token prefill (`nsys`) | 2.51 s → 2.45 s; dense Q8_0 GEMMs 0.088 → 0.132 s (+1.8% of the total) | not profiled |
| Prefill of `long_spec_8k` (14,854 tokens), two runs each, back to back | 72.9, 71.6 s → 69.7, 70.0 s | 227.4, 227.4 s → 206.6, 206.6 s |

Today the split costs nothing end to end: 90% of prefill time is the expert GEMM over the 22–25 spilled layers. Those launches take a median of 27 ms (1.4 ms when resident) because every 64-row tile reads its expert across PCIe. The Titan V's FP16 run is reproducibly *slower* by 10%. The probable cause is routing: the two modes route some tokens differently, which changes how many tiles, and so how many PCIe reads, each chunk takes. This was not traced further.

The cost will show once Q3 keeps the experts resident: then the expert GEMMs dominate at the ×1.4–1.6 above, so up to roughly a third more prefill time **[estimate]**. Q4 can measure cheaper variants then, such as splitting only the dense GEMMs, against these Q2 numbers.

## Speed (a reference, not a target)

Reduced configuration, experts of 22–25 layers read across PCIe on every chunk; prefill with `ubatch` 512; the GDN recurrence token by token; QSA one block per query and head. Q3 (placement, T3) and Q4 (chunked GDN and QSA, fusion) work on these.

| | 3080 Ti | Titan V |
|---|---|---|
| Decode, short context | 0.11–0.17 s/token | 0.20–0.26 s/token |
| Prefill, 480 tokens | 2.4 s | 7.4 s |
| Prefill, 14,854 tokens | 70–73 s (about 210 tok/s) | 207–227 s (65–72 tok/s) |
| Prefill, 44,470 tokens | 221 s (201 tok/s) | not run |

## Tests

- `test_qwen4_cuda` (gpu, new, 9 tests, both cards): the six kernel tests above, then on the real model `MatchesCpuReferenceOnEachCard` (chat_hello and 12 teacher-forced steps within the bands; `reset()` repeats them bit for bit), `ChunkingAgrees` (ubatch 512 against 5: the tensor-core path against the mat-vec path) and `ExpertSpillIsExact` (4 more layers' experts in host memory: identical logits). All pass.
- `test_cuda_kernels`: Q4_K added to the decode, mat-vec, GEMM and MoE-block tests on both cards. Passes.
- Tiers: unit 186/186, cpu-model 40/40, gpu 60/61 (`-j1`). The failure is `InklingEngine.TelemetryFramesAreFilledAndHarmless`, a timing assertion (first inter-GPU hop under 1 ms; measured 1.09–1.52 ms against a 0.12 ms mean). It predates Q2: alternating six runs each, it failed 2 of 6 on a build of the committed HEAD (f431ba8) and 2 of 6 on this tree.

## Decisions for you

1. **Split activations for Qwen4's prefill GEMMs.** **[decision 2026-12-18]** On. Qwen4 gets its own optimisations wherever they pay, rather than reusing Inkling's paths at a cost in performance or accuracy. Recommended was: on, as now (`CudaModel::Options::split_activations`, default true for Qwen4; Inkling unchanged). Without it a third of the short cases fall outside the bands against Doli's own reference, depending on the card, with one decisive flip; with it the two backends agree to f32 level apart from exact ties. Cost: see above. The alternative is FP16 as for Inkling, gated on pooled numbers only.
2. **How a router tie is judged between Doli's backends.** **[decision 2026-12-18]** Option (a). With the split on, the one remaining miss is a tie 4·10⁻⁶ wide that no implementation can decide the same way without bit-identical arithmetic. Options:
   - (a) *Recommended:* gate on the main 5.9 bands per case, and accept a case outside them when there is no decisive flip and `bench/oracle/tie_trace.py` (new) traces its first divergence to a router tie narrower than 10⁻⁴ (relative to the logits). On `chat_multiturn` it finds layer 10, experts 43/25, gap 1·10⁻⁶ on the 3080 Ti; on the Titan V a smaller jump only at layer 39 (gap 1.2·10⁻⁵).
   - (b) Gate on pooled bands over the set (likely mean ≤ 0.05, plausible mean ≤ 0.1, no decisive flips), and report per-case numbers.
   - (c) Keep the per-case bands strict, and count this case as a known exception.
3. **FP16 indexer keys and K/V in Q2.** Spec 5.2 names FP8 indexer keys and NVFP4 K/V rows. Q2 keeps FP16, the CPU reference's precision, so the kernels could be checked exactly; the 8-bit and 4-bit formats come with Q3's K/V work and are judged there against these FP16 runs. **[noted 2026-12-18]**
4. **Expert spill order.** `choose_host_experts` spills whole layers, last layers first. It is a stand-in until Q3's per-expert planner (spec 6.2); no change proposed. **[noted 2026-12-18]**
