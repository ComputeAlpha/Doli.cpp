# H1 report: Qwen4 on one card and on the CPU

Branch `engine-build/qwen4`, 2026-12-18. Spec: `docs/qwen4_spec.md` 17 (hardware configurations), 6.3 (T3). Nothing is committed; the changes are in the working tree for review.

Configurations (17.1): **A** both cards, **B** Titan V alone, **C** 3080 Ti alone, **D** CPU alone. As 17.6 asks, B and C were run with the other card hidden (`CUDA_VISIBLE_DEVICES`), and D with `--devices cpu`. Default modes: `256k` on one card, `64k` on the CPU.

## Exit criteria (17.6, Qwen4)

| | B, Titan V | C, 3080 Ti | D, CPU |
|---|---|---|---|
| **Numerical** against the CPU reference (`doli-validate`, 16 cases, 64 steps) | Lossless formats (F16 K/V and keys): **16/16**. `256k` formats: fail the bands like dual did in Q3 (decision 1) | Lossless: **16/16** with the final settings. With 512-token chunks `chat_multiturn` missed at 0.916, Q2's router tie (dual: 0.915), with every argmax matching; the tie moves with the placement. `256k` formats: as B | **16/16, bit-identical** (Δ 0.000 on every case) |
| **Numerical**: llama.cpp oracle | Through the reference (Q1 decision: layer-by-layer check) | same | Same numbers as the reference in Q1, case for case |
| **Function**: passkey at the default mode's size | 260K: **pass**, prefill 411 tok/s | 260K: **pass**, prefill 615 tok/s | 64K: **pass**, prefill 204 tok/s |
| **Function**: tool grammar, vision, rewind, agent | Q5–V0 (below) | same | same |
| **Speed**: decode, empty / 262K (D: 65K), synthetic tokens | 50.5 / 48.9 (other runs today: up to 53.8 / 50.2) | 65.2 / 64.4 | 18.0 / 16.8 |
| **Speed**: decode on real text, empty / 262K (D: 65K) | 56.5 / 52.8 | 68.4 / 65.2 | 17.0 / 16.1 |
| **Speed**: prefill, 4,096 tokens | 484 tok/s (other runs: 481–520) | 847 tok/s | 215 tok/s |
| **Floor**: llama.cpp holding the same context (below) | decode met; prefill level (484–520 vs 485) | decode met; prefill met at 4,096 tokens, 3–5% short at 512 | decode met (+7% empty, +14% at 65K); prefill level (215 vs 212–216) |
| **Placement**: decode evaluations from VRAM / CPU, real text | 34% / 66% (`64k`: 45% / 55%) | 37% / 63% (`64k`: 48% / 52%) | 0% / 100% |

The speed rows are appended to `bench/history.csv` (tool `doli-bench-qwen4`, `config` `gpu0 NVIDIA TITAN V`, `gpu0 NVIDIA GeForce RTX 3080 Ti`, `cpu`). Section 17.4 estimated 25–40 tok/s decode on B, 30–50 on C, and 10–18 decode with 50–90 prefill on D. The measurements exceed all of these.

**No regression on A.** The dual path's only changes are the shared CPU matmul blocking, which T3 also uses, and `t2_min_tokens`, which now defaults to automatic but resolves to 0 on two cards as before. Measured back to back against HEAD (aa974de, built from `git archive`), alternating, `256k`:

| | HEAD, tok/s | H1, tok/s |
|---|---|---|
| decode, empty | 73.6, 79.7 | 78.4, 74.8 |
| decode, 131K | 73.2, 77.0 | 75.8, 73.7 |
| prefill 4,096 | 963 (outlier), 1,434 | 1,515, 1,425 |

## A, both cards (re-run after H1, 2026-12-18)

Requested after the decisions, before Q5: the same checks on the final H1 build.

| | A, both cards |
|---|---|
| **Numerical**, lossless formats (`256k --kv f16 --idx f16`) | 15/16. `chat_multiturn` misses at 0.952 likely: Q2's router tie, every argmax matches (C showed 0.916 at 512-token chunks) |
| **Numerical**, `256k` and `1m` formats (decision 1: KL/NLL A/B against F16) | Q8 rows: KL 0.0025–0.0085, ΔNLL ≤ +0.0025. NVFP4 rows: KL 0.0069–0.0234, ΔNLL ≤ +0.0051. Same as Q3. The bands with these formats fail on 9 cases, as in Q3 |
| **Function**: passkey, 260K | **Pass**, prefill 1,307 tok/s, answer decoded at 61.9 tok/s |
| **Speed**: `256k` decode, empty / 131K / 262K | 79.6 / 76.9 / 75.4 tok/s (real text: 82.2 / 77.6 at empty / 262K) |
| **Speed**: `1m` decode, empty / 524K / 1,040K | 82.3 / 67.6 / 64.3 tok/s |
| **Speed**: prefill 4,096 tokens | `256k` 1,501–1,515 tok/s (one run at 979, see below), `1m` 1,456 |
| **Floor** (llama.cpp b13415, Q0) | 47.3 tok/s decode and 466 tok/s prefill at 256K: met (1.6× and 2.8×) |
| **Placement**: decode evaluations from VRAM / CPU | `256k`: 89.5% / 10.5% on real text (synthetic: 85–88%); `1m`: 89–92% |

One `256k` run measured 979 tok/s prefill. Six further runs (three of the same command) gave 1,501–1,515, and HEAD's build had a 963 outlier this morning, so it is the shared cards, not a regression. Both rows are in `bench/history.csv`.

## The floors

The floors come from llama.cpp b13415, `-ngl 99 -ncmoe N -nopo 1 -fa 1 -ub 256 -ctk q8_0 -ctv q8_0 -t 16`. N is the smallest number of CPU-MoE layers that still holds the context. llama-bench allocates K/V only for the tokens it runs, so a bench at empty context can keep more experts in VRAM than a server holding 256K ever could. Each floor is therefore given at the N that holds the mode's context, plus the short-context best for reference.

**C, 3080 Ti:**

| | llama.cpp | Doli |
|---|---|---|
| `256k` context (N = 32): decode empty / at 262K | 62.8 / 52.9 | 65.2 / 64.4 (text 68.4 / 65.2) |
| `256k`: prefill pp512 / pp4096 | 767 / 808 | 740 / 847 |
| `64k` context (N = 25): decode empty / at 65K | 71.3 / 62.1 | 68.4 / 65.3 (text 76.4 / 74.4) |
| `64k`: prefill pp512 / pp4096 | 880 ± 62 / 952 | 838–860 / 950 |
| Short-context best (N = 24): decode / pp4096 | 71.5 / 979 | — |

**B, Titan V:**

| | llama.cpp | Doli |
|---|---|---|
| `256k` context (N = 33): decode empty / at 262K | 48.1 / 31.4 | 50.5–53.8 / 48.9–50.2 (text 56.5 / 52.8) |
| `256k`: prefill pp512 / pp4096 | 469 / 485 | 473 / 484–520 |
| `64k` context (N = 26): decode empty / at 65K | 51.8 / 44.2 | 54.0 / 51.1 (text 59.2 / 56.8) |
| `64k`: prefill pp512 / pp4096 | 560 / 578 | 572 / 566 |

**D, CPU** (`-ngl 0 -t 16 -ub 256 -fa 1`; 32 threads are much worse for both):

| | llama.cpp | Doli |
|---|---|---|
| decode empty / 32K / 65K | 16.9 / 15.1 / 14.8 | 18.0 / 17.1 / 16.8 |
| prefill pp512 | 212–216 | 216 (4,096 tokens: 215) |

The token streams differ. llama-bench decodes random ids. `doli-bench` feeds ids 1000–1999 chosen by the model (the "synthetic" rows), or with `--decode-text` this repository's docs, teacher-forced (the "text" rows). llama.cpp places whole layers, so its share of VRAM hits is fixed: 15 of 40 layers at N = 25 is 37.5% for any text. Doli ranks experts by use, so its share depends on the text. Synthetic ids reach the least-used experts and hit VRAM less often than uniform routing would; real text hits it more often. Read the text rows as what a user sees, and the synthetic rows as a worst case.

## What was built

| Area | Files | Notes |
|---|---|---|
| Fast CPU session | `graph/qwen4/fast_cpu_session.{h,cpp}` | Same per-value arithmetic as the reference, so logits are bit-identical (tests below). FP16 K/V and indexer caches, lazily zero-paged. Attention tiles share each K/V row across a group's 8 heads. Indexer selection is scored in parallel, and for long histories it uses a chunked local top-k merged with `nth_element`. The GDN step is fused into one pass over 4 interleaved rows. The causal conv is vectorised, 16 channels per vector. The HC mixers use 8-row interleaved norms, and small calls split by dimension instead of by token. `set_position_for_timing` makes a random filled cache for benchmarks |
| Shared element-wise helpers | `graph/qwen4/cpu_ops.h` | Moved unchanged out of `cpu_session.cpp` so the two sessions share them. Adds `rms_norm_rows`, which keeps 8 rows' sequential double sums in flight |
| CPU matmul blocking | `backend/cpu/ops.cpp` | Row groups sized to the input width (4–64 rows, about 128K floats per group), 4-token blocks, 1,024-wide K chunks. Calls over 768 tokens run in 512-token slices, and calls with few rows split by tokens as well. One thread: 146 → 212 GFLOPS. Results are bit-identical; `Ops.MatmulTokenBlocksMatchOneTokenExactly` now also covers the pooled path |
| Start-up selection | `graph/qwen4/runtime.{h,cpp}` | `Runtime` resolves `--devices auto/cpu/N/N,M` to dual, gpuN or cpu. It checks the AVX-512 baseline and picks the default mode (`64k` on the CPU, else `256k`). It builds the engine or the CPU session and reports the plan as JSON (the CPU plan gives the cache size) |
| Automatic T2 on one card | `graph/qwen4/engine.{h,cpp}` | At start-up a one-card engine times three 64 MiB host-to-device copies. At 8 GB/s or more it sends cold experts with at least 96 of a chunk's tokens to the card through mapped memory (T2), and raises the chunk to 1,024 tokens. Otherwise everything cold stays on the CPU and the chunk stays at 512. `t2_min_tokens` and `ubatch` still override it. Two cards: off, as decided in Q4 |
| Tools | `doli-bench --devices --threads --history --decode-text`, `doli-validate --backend fastcpu` | `doli-bench` runs through `Runtime`, prints the configuration, the chunk size, the T2 threshold with the measured link rate, and per decode fill the share of expert evaluations served from VRAM and from the CPU. `--history` appends rows with the configuration |
| Tests | `test_qwen4_model` (cpu-model): `FastCpuSessionMatchesReferenceExactly` (2,600-token prompt across five chunk boundaries and the chunked selection, then 4 steps), `FastCpuSessionSmallChunksMatchReference` (chunks of 3 and 5), `FastCpuSessionTimingFill`. `test_qwen4` (unit): `Qwen4Runtime.DevicesAndModes` | All pass: unit 190/190, cpu-model 43/43, GPU 70/70 (`-j1`) |

## Findings

**CPU prefill is now at llama.cpp's level.** The reference ran at 117–160 tok/s. The fast session runs at 215–220, against llama.cpp's 212–216. The remaining cost per token is experts 1.6 ms, QKV 0.8, HC mixers 0.77, `ssm_out` 0.32 and everything else under 0.25 each. Experts run in f32 at 1.3–1.6 TFLOPS. llama.cpp's integer path reaches the same overall rate by a different route. Q4 found the Q8 expert variants slower than f32 on this CPU, and they would end bit-identity, so I stopped there. Decode reads 3.27 GB of weights per token. Peak streaming is about 68 GB/s, which bounds decode at about 48 ms per token; the session takes 56 ms.

**T2 pays on the 3080 Ti's link and not on the Titan V's.** The Titan V's link measures 3.3 GB/s and the 3080 Ti's 13.3. The 3080 Ti trains at Gen 2 when idle and does not reach x16 Gen 4 rates here, but 13.3 is enough. Prefill of 4,096 tokens by threshold (minimum tokens per cold expert for T2; 0 = off), at a 512-token chunk:

| threshold | 0 | 16 | 48 | 96 | 128 | 256 |
|---|---|---|---|---|---|---|
| C, tok/s | 656–686 | 425 | 732 | 754–770 | 708–751 | 682–698 |
| B, tok/s | 517 | 156 | 296 | — | 470 | — |

At 1,024-token chunks C gains another 8% (825–856 against 738–787 at 512) with no decode cost, since about 160 fewer experts are resident. At 2,048 it displaces too many experts and loses. On B, 1,024 gains nothing for prefill and costs 2% decode. Rather than hard-code the cards, the engine measures the link (above), so B picks T2 up by itself if the Titan V moves to an x16 slot (17.3).

**The planner's predicted VRAM share is optimistic on one card.** The plan predicts the share of decode evaluations served from VRAM from the calibration table it was ranked on: 0.63 on C and 0.59 on B. Measured on the docs text, it is 0.37 and 0.34. With only 22–26% of experts resident, the ranking reaches further down the table, where 12.8K calibration tokens give poor estimates. In dual this mattered less, because 58–87% resident left only 3% cold (Q3). The server's usage aggregates (spec 6.2) are the planned fix.

**K/V formats, not the one-card path, make the `256k` mode fail the bands.** One card in `256k` gives nearly the same per-case numbers as Q3's dual run with Q8 K/V and FP8 keys (`chat_code` 0.331 against 0.329, `chat_effort_xhigh` 0.669 against 0.669, `chat_multilingual` 0.432 against 0.431). With F16 K/V the only other failure is `long_spec_8k`, which is FP8 keys, as in Q3's F16/FP8 run. With F16 keys as well, it passes (0.337 on B, 0.227 on C). Q3 decided to judge these formats by KL and NLL, not by the bands.

## Decisions for you

1. **Numerical gate for one card.** **[decision 2026-12-18: as recommended]** I propose the same rule as dual: the 5.9 bands with lossless formats (F16 K/V and keys), which B and C both pass 16/16, plus Q3's KL/NLL A/B for the `256k` and `1m` formats. Running the bands on `256k` formats repeats Q3's failures and says nothing about the one-card path.
2. **Prefill floors.** **[decision 2026-12-18: accept parity, re-measure after a slot change]** C meets them at 4,096 tokens in both modes. B is level: 566 against 578 at `64k`, and 484–520 against 485 at `256k`. C's short prompts (512 tokens) are 3–5% under llama.cpp's, within its run-to-run spread. Closing B's last few percent needs a faster CPU expert prefill, meaning an integer kernel, which ends bit-identity with the reference on the T3 path. Or the Titan V moves to an x16 slot, where T2 turns on by itself. *Recommended:* accept parity now and re-measure when the slot changes (17.3).
3. **Modes on the CPU.** **[decision 2026-12-18: as recommended; `Runtime` now refuses `1m` on the CPU, test `RuntimeRefusesOneMillionOnTheCpu`]** `64k` stays the default. The CPU session keeps FP16 caches: 1.5 GiB at 64K, 5.8 GiB at 256K and 23.1 GiB at `1m`, beyond the 31 GiB file. `1m` leaves too little of 62 GiB for the server and the aux engine. A 256K prompt takes about 23 minutes to prefill. *Recommended:* allow `64k` and `256k` on the CPU and refuse `1m` there with a clear message. Decided in Q4: agents use `1m`, so on a CPU-only machine the agent profile would fall back to `256k`.
4. **[decision 2026-12-18: relabel in Q7]** **Test labels (17.6: `cpu`, `gpu1`, `gpu2`), still open from H0.** The new tests use the existing tiers: unit, cpu-model and the GPU tests. *Recommended:* relabel once for both models in Q7, when the server tests change anyway.

## Not done here

- **Function rows that belong later:** rewind and the drafter (Q5), vision and the tool grammar (Q6), the server and `hello` (Q7), the VS Code agent (V0). `FastCpuSession::verify/commit` throw until Q5 brings the drafter.
- **`doli_engine` does not use `Runtime` for Qwen4 yet;** the server wiring is Q7. `parse_ids` is duplicated from Inkling's runtime; it is ten lines, and I left it.
- **The CPU session's frames and telemetry are stubs.** Expert-evaluation counts are real; the rest comes with Q7's telemetry.
- **CUDA graphs on one card** follow Q5, as decided for dual.
