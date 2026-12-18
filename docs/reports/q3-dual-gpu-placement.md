# Q3 report: Qwen4 dual GPU and placement

Branch `engine-build/qwen4`, on top of Q2 (3f59c5d); uncommitted. Spec: `docs/qwen4_spec.md` 6, 14 (Q3).

## Exit criteria

| Criterion | Result |
|---|---|
| 256K functional (passkeys) | **Met.** Three 249,964-token prompts, needle at 10%, 50% and 90%: all found. Prefill 191–193 s (**1,300 tok/s**; llama.cpp in Q0: 466 at 256K), the answers decoded at 52–61 tok/s |
| 1M functional (passkeys) | **Met.** One 1,040,006-token prompt with three needles at 1%, 50% and 99% (tokens 10,399, 519,950 and 1,029,501): the answer lists all three. Prefill 1,279 s (813 tok/s) with 30,390 storage blocks rolled out to host memory; the answer decoded at 34.3 tok/s |
| Decode ≥ the Q0 baseline at 256K (47.3 tok/s, llama.cpp b13415) | **Met: 62.9 tok/s** at 262,000 positions (76.1 empty, 71.8 at 32K, 69.8 at 128K), both cards, NVFP4 rows, cold experts on the CPU. With Q8 rows 61.0 |
| NVFP4 A/B reported | **Reported; NVFP4 falls short of what the spec's gate expected. Requires decision 1.** Against F16 rows: next-token KL 0.024 (docs) / 0.011 (code), mean NLL +0.0039 / +0.0022 nats, top-1 agreement 93.8% / 98.1%. Q8 rows: KL 0.0085 / 0.0030, NLL +0.0010 / +0.0002, top-1 96.2% / 99.0%. In the per-case 5.9 bands against the CPU reference, NVFP4 leaves 11 of 16 short cases outside (3 decisive flips), Q8 7 (2), F16 1 (the known router tie) |
| Host-side KV exactness | **Met.** `HostKvIsExact`: `1m` mode with 6 of 26 blocks per layer in VRAM (200 rolled out, 47 promoted, 1.37M rows read from host memory) gives bit-identical logits to the all-VRAM run, prefill and decode |
| Selection statistics reported | **Reported** (below): at 262K decode, 86% of selected blocks lie 32K–256K back; real-text figures from the passkey runs |
| Spill verified under reduced budgets | **Met.** `ReducedBudgetWithinBands`: the 3080 Ti capped at 6 GiB, 8,509 of 10,240 experts on the CPU, within the bands of the CPU reference (worst plausible 0.000). `ExpertSpillIsExact`: T2 with a 6 GiB budget gives bit-identical logits to the default budget |

## What was built

- **Per-expert placement.** `graph/qwen4/placement.{h,cpp}`:
  - `UsageTable` reads a usage table (`bench/calibration`, the layout of `bench/oracle/expert_usage.cpp`). It scores an expert by its decode count, with prefill counts only to break ties.
  - `make_plan` splits the layers between the stages. By default it gives the first card (the Titan V) as many whole layers as fit, all their experts included (spec 6.2's Titan V rule). Then each stage fills its remaining budget with its own layers' experts, best score first across layers.
  - The plan is JSON (`Plan::to_json`) and is printed by the tools.
- **Pointer tables for experts.** `cuda::Weight::expert_ptr` is a device array of per-expert pointers, used by the four expert kernels (mat-vec, grouped mat-vec, both GEMMs).
  - A resident expert points into VRAM.
  - A T2 expert points into mapped pinned memory.
  - A T3 expert is null, and the kernel writes zeros for its rows.
  - The placement is therefore any subset of experts, not whole layers (`ExpertPointerTables`: permuted, null and host entries against a stacked tensor, bit-exact).
- **T3, cold experts on the CPU.** `graph/qwen4/cpu_experts.{h,cpp}` (`CpuExperts`) groups the routing slots that select cold experts, evaluates gate and up (SiLU fused) and then down, and sums in routing-slot order.
  - In the session, each layer with cold experts forks onto an auxiliary stream. The MoE input and routing are copied to the host, a host callback runs the CPU work, and the sum is copied back.
  - The main stream meanwhile runs the resident experts and the shared expert, then adds the CPU's sum.
  - Precision options: f32 (default) and 1, 2 or 3 levels of Q8 activations (below).
- **`qwen4::Engine`** (`graph/qwen4/engine.{h,cpp}`) does the following in order:
  1. Measures free memory on each card.
  2. Plans.
  3. Builds one `CudaModel` per stage.
  4. Creates the T3 thread pool (physical cores) when there are cold experts.
  5. Builds the session.

  It is used by `doli-validate --backend cuda|dual`, `doli-bench` and `doli-calibrate --usage`.
- **`qwen4::CudaSession`, rewritten for stages.**
  - The stages run in pipeline order, with a double-buffered pinned hand-off of the 4 × 2,048 residual streams. A stage waits only on the previous stage's event.
  - Cache formats come per mode (`ModeSpec`), overridable with `--kv f16|q8|nvfp4` and `--idx f16|fp8`.
  - K/V rows live in 256-row storage blocks behind a block table, in VRAM or mapped host memory.
  - Raw indexer keys are kept only for the incomplete block: 4 rows per layer instead of the context, which saves about 640 MiB at 256K.
  - The session reports statistics: selections by distance, host rows read, roll-outs, promotions and T3 time.
- **Cache formats** (`backend/cuda/hybrid.{h,cu}`):
  - **NVFP4 rows:** an f32 scale per head row, then ggml NVFP4 blocks: 148 bytes per head of 256, so 592 bytes per token per layer against the spec's 576. The row scale keeps every UE4M3 sub-block scale in its normal range for small V rows.
  - **Q8 rows** (new, for the A/B): 8 FP16 scales then 256 int8 values per head, 1,088 bytes per token per layer.
  - **FP8 indexer keys:** 128 E4M3 values and an f32 scale, 132 bytes per block.
- **`1m` mode, rolling host-side rows** (spec 6.4):
  - Writes always go to VRAM.
  - When a layer's VRAM blocks are full, the least recently selected block, outside the chunk being written, moves to pinned host memory, where attention reads it directly.
  - Promotion: a host block selected in the last pass swaps with a VRAM block not selected in it, at most 8 per pass and only between passes.
  - Selection counts come from the selection kernel's integer atomics. They are read only once a layer's VRAM blocks are three quarters used, so below that the mode costs the same as `256k`.
- **QSA for decode at depth** (not planned for Q3; found by the 256K measurement). Q2's kernels ran one CTA per query: at decode, one CTA scored all 65,536 pooled keys of a layer, then selected. That gave 9 ms per layer at 256K and **8.7 tok/s**.
  - The indexer now scores in a separate kernel, one thread per pooled key over the whole GPU, in dimension order.
  - Selection keeps the 8-bit radix select, now with warp-aggregated histogram atomics and a warp-ballot compaction.
  - Attention is split over the selected rows, flash-decoding style. One CTA takes 64 rows for the 8 query heads that share a KV head, so each row is decoded once for 8 heads. It runs an online softmax per head, merges warps in a fixed order, and a second kernel merges the splits.
  - Result at 262K: 47.4 tok/s with the kernels alone, 62.9 with T3 parallelised (below).
  - **Prefill at depth:** the scalar scoring is O(T × blocks) FMAs per chunk, which made a 250K prompt take an estimated 1–2 hours and 1M impossible. With FP8 keys, chunks of 16 or more queries are now scored on tensor cores:
    - The queries are split into high and low FP16 parts against FP16-converted FP8 keys (exact), with f32 accumulation.
    - Error ≤ 8.4·10⁻⁷ of the row maximum on both cards (`IndexerTensorCoreScores`).
    - F16 keys (`64k`, the validation mode) keep the exact dimension-order path.

    One 512-token chunk after a timing fill, without the two cards' pipelining:

    | Mode | Empty | 64K | 128K | 250K | 512K | 1.04M |
    |---|---|---|---|---|---|---|
    | `256k` | 871 | 720 | 708 | 671 | | |
    | `1m` | 852 | | | | 431 | 324 |

    In `1m` mode the timing fill's random keys scatter the selection over host blocks, which is the worst case.
  - The validation and A/B runs above predate the tensor-core scoring. It changes scores by under 10⁻⁶ relative and applies only to prefill chunks with FP8 keys.
- **Calibration:** `doli-calibrate <qwen4.gguf> --usage`.
  - It runs 32 new prompts (`eval/engine_prompts/qwen4/calibration.jsonl`; code, tool use, maths, writing, translation; disjoint from the Q0 prompts) with greedy generation on Doli's engine.
  - It counts routing per layer from a device counter in the router, apart for prompt tokens and generated tokens.
  - Output: `bench/calibration/qwen4-usage-doli.json`, 3,196 prompt and 9,601 generated tokens, 2.5 minutes. `doli-validate` and `doli-bench` use it by default (`--usage uniform` turns it off).
- **Tools:**
  - `doli-bench <qwen4.gguf>`: decode at fill depths, prefill, passkeys (one or several needles per prompt) and `--ab`, a cache-format A/B by KL and NLL.
  - `doli-validate --backend dual`.
  - `--cold t2|t3`, `--t3 f32|q8x3|q8x2|q8`, `--vram-rows`, `--budget-mib`.

## Placement

256k mode, NVFP4 rows, both cards, 400 MiB reserve per card (spec 6.6 for comparison):

| | Titan V | 3080 Ti |
|---|---|---|
| Layers | 0–16 (spec: 0–15) | 17–39, LM head |
| Budget (free minus reserve) | 9,894 MiB | 10,676 MiB |
| Base weights, caches, state, scratch | 2,108 MiB | 3,208 MiB |
| Routed experts in VRAM | 4,352 (all 17 layers) | 4,425 of 5,888 |
| Margin | 442 MiB | 0 (filled by experts) |

- **1,463 experts (2,468 MiB) are cold.** That is 14.3% of expert bytes, against the spec's 25% with the drafter and 19% without; the drafter is not loaded yet (Q5).
- With Q8 rows: the Titan V takes layers 0–15, and 2,192 experts (3,699 MiB) are cold.
- The planner fits one more layer on the Titan V than the spec's split, because Doli's scratch is smaller than the estimate.

**Ranking.** The ranking uses Doli's own calibration table and is scored on the Q0 capture's generated tokens (different prompts, llama.cpp's routing). Results by share of each layer's experts kept resident:

| Resident share | Cold share of decode accesses | Uniform routing |
|---|---|---|
| 60% | 12.7% | 40% |
| 80% | 3.7% | 20% |
| This plan (layers 17–39 at 58–87%) | **3.0% overall**, about 10 CPU expert evaluations per token | — |

The ranking carries over between the two engines and prompt sets: ranked the other way round (Q0 table, Doli prompts), 60% leaves 14.9% cold.

The decode benchmark feeds synthetic token ids, which route to 21–30 cold experts per token, so its T3 load is pessimistic. Real text in the passkey answers routed to about 11.

## Cold experts: T3 and T2

Decode, 256k mode, both cards, back to back:

| tok/s | empty | 32K | 128K | 262K |
|---|---|---|---|---|
| T3, cold experts on the CPU | 76.1 | 71.8 | 69.8 | **62.9** |
| T2, cold experts read across PCIe | 59.7 | 57.5 | 58.6 | 51.9 |

Prefill of 32,768 tokens, ubatch 512: **T3 1,392 tok/s, T2 1,063 tok/s**.

- T3 wins at both, as H0 found for Inkling. Both are now the default. The spec's expectation (T2 for prefill above a row threshold) did not hold: at 512-token chunks the CPU takes about 84 ms per chunk, overlapped with the GPU's resident experts, while T2 reads each cold expert's tiles across the link.
- A per-expert row threshold could still help at larger chunks. That is spec Q4's cold-expert prefill policy.

T3 decisions made while building it:

- **Parallel at decode.** At first T3 ran serially whenever a layer had fewer than four routed slots × threads, which is every decode step. It used 6–11 ms of CPU per token and gave 39–54 tok/s. Splitting every expert's rows over the pool brought it to 1.3–1.6 ms.
- **f32 activations.** Qwen4's routing amplifies small differences in the MoE output. With Q8 activations (VNNI, one level) the 3080 Ti's run left the bands of the CPU reference (worst plausible 2.2). Two remedies were measured against the f32 path on real experts (`CpuExpertPrecision`):

  | Path | Max error / max output |
  |---|---|
  | Q8, one level | 0.6–0.9% |
  | Two levels (Q8 of the rounding residual) | 2.4–3.6·10⁻⁵ |
  | Three levels | 1.3–2.2·10⁻⁶ |

  Even three levels move one plausible token by 0.78 nats on one test prompt: a 10⁻⁶ change flips a router tie, the decision-2 situation of Q2.
- The f32 path (weights decoded to f32 rows, the CPU reference's arithmetic) is bit-identical to the reference. **At decode it is also the fastest** (1.3 ms against 2.2–2.5 ms for three levels), because one or two tokens per expert make the cost the decoding of the weights.
- **The default is f32.** The Q8 levels remain as options for long prefill chunks.

## NVFP4 A/B

**The per-case bands cannot judge a lossy format for this model.** Even Q8 rows (0.6% worst row error, the format M1.3 accepted for Inkling inside the bands) leave 7 of 16 cases outside. The comparison below was therefore measured by distribution:

- Two sessions share the same weights, one with F16 rows and keys, one with the format under test.
- Both are teacher-forced over 16K tokens of the repository's documents and 16K of its C++ (`doli-bench --ab`). Every position is compared: KL(F16 ‖ format) of the next-token distribution, change in the mean NLL of the actual next token, and top-1 agreement.
- Positions below 2,048 are reported apart: there the indexer selects everything, so only the K/V rows matter. Above 2,048 the indexer keys also matter.
- Control: F16 against F16 gives exactly 0.

| Rows : indexer keys | KL docs <2K / ≥2K | KL code <2K / ≥2K | ΔNLL docs / code (≥2K) | Top-1 docs / code (≥2K) |
|---|---|---|---|---|
| F16 : FP8 | 0 / 0.0078 | 0 / 0.0026 | +0.0000 / +0.0006 | 96.5% / 99.1% |
| Q8 : FP8 | 0.0079 / 0.0085 | 0.0026 / 0.0030 | +0.0010 / +0.0002 | 96.2% / 99.0% |
| NVFP4 : FP8 | 0.0183 / 0.0238 | 0.0058 / 0.0105 | +0.0039 / +0.0022 | 93.8% / 98.1% |
| NVFP4 : F16 | 0.0183 / 0.0238 | 0.0058 / 0.0105 | +0.0045 / +0.0001 | 93.8% / 98.0% |

(Docs: F16 NLL 1.369. Code: 0.326. A ΔNLL of +0.004 is +0.4% perplexity on docs, +0.7% on code.)

What the table shows:

- **FP8 indexer keys are nearly free.** They change which blocks are picked at some positions (KL 0.008 on docs), with no measurable cost in NLL. On top of NVFP4 rows they add nothing visible.
- **About 0.003–0.008 KL appears for any small perturbation.** It comes from Qwen4's router sensitivity: 0.6%-error Q8 rows produce the same KL as FP8 keys.
- **NVFP4 rows cost about 2.5–3× that floor.** Perplexity rises 0.3–0.7%. One next token in 16 (docs) or 50 (code) changes its arg-max against F16.

Per-case 5.9 bands against the CPU reference, dual, short cases pooled (704 steps):

| Run | Likely mean / p90 / max | Plausible mean / p90 / max | Flips near / decisive | Cases outside |
|---|---|---|---|---|
| 64k mode (F16 : F16) | 0.004 / 0.001 / 0.915 | 0.018 / 0.005 / 1.057 | 0 / 0 | 1 (`chat_multiturn`, Q2's router tie) |
| 256k, F16 : FP8 | identical on short cases | | 0 / 0 | 1 |
| 256k, Q8 : FP8 | 0.048 / 0.122 / 2.566 | 0.166 / 0.480 / 5.432 | 10 / 2 | 7 |
| 256k, NVFP4 : FP8 | 0.089 / 0.254 / 4.042 | 0.289 / 0.936 / 5.203 | 13 / 3 | 11 |

`long_spec_8k` (14,854 tokens), worst likely / plausible / mean:

| Run | Result |
|---|---|
| 64k mode | 0.274 / 0.502 / 0.078 |
| F16 : FP8 | 0.498 / 1.210 / 0.203 |
| Q8 : FP8 | 0.556 / 1.198 / 0.178 |
| NVFP4 : FP8 | 0.840 / 2.571 / 0.280 |

For scale: Q1 measured llama.cpp's CPU backend against its own GPU backend at a pooled 0.063 likely mean and 0.204 plausible mean on the same cases. Q8 rows fall inside that spread, NVFP4 rows outside it.

Memory at 256K:

| | Bytes per token per layer | 10 layers |
|---|---|---|
| NVFP4 rows + FP8 keys | 592 + 33 | 1,563 MiB |
| Q8 rows + FP8 keys | 1,088 + 33 | 2,802 MiB |

Q8 costs 729 more cold experts (2,192 against 1,463) and 2–3% decode speed (61.0 against 62.9 tok/s at 262K). In `1m` mode the host-side rows (the 768K positions beyond the VRAM budget, 10 layers) take 8.0 GiB of pinned RAM with Q8 against 4.3 GiB with NVFP4.

## Long context

`doli-bench --passkey`: chat prompts (reasoning off) built from the repository's docs, the needle "IMPORTANT: passkey is N" at the given fraction of the body, greedy answer. Both cards, NVFP4 rows, FP8 keys.

| Prompt | Needles | Prefill | Answer decode | Result |
|---|---|---|---|---|
| `256k`, 249,964 tokens | 10% | 192.8 s, 1,297 tok/s | 52.3 tok/s | found |
| `256k`, 249,965 tokens | 50% | 191.7 s, 1,304 tok/s | 55.5 tok/s | found |
| `256k`, 249,964 tokens | 90% | 191.1 s, 1,308 tok/s | 61.2 tok/s | found |
| `1m`, 1,040,006 tokens | 1%, 50%, 99% in one prompt | 1,278.5 s, 813 tok/s | 34.3 tok/s | all three found |

In the 1M run, each QSA layer kept 1,024 storage blocks (262,144 rows) in VRAM. 3,039 per layer went to host memory, 4.3 GiB over the 10 layers. During prefill, 97,824 blocks were promoted back: about 6 per layer per chunk once counting started at three quarters of VRAM used, close to the 8-per-pass limit.

Decode at depth in `1m` mode (timing fills; the random indexer keys scatter the selection over host blocks, the worst case):

| | Empty | 262K | 512K | 1.04M |
|---|---|---|---|---|
| Decode, tok/s | 76.7 | 62.1 (`256k`: 62.9) | 42.5 | 34.2 |
| Rows read from host memory per token | 0 | 0 | 7,536 | 13,623 |
| Promotions per token | 0 | 0 | 80 (the limit) | 80 (the limit) |

Below the roll-out point `1m` decodes as fast as `256k`. Beyond it the cost is the scattered host reads (13.6K rows, about 8 MB per token, through mapped memory in 592-byte pieces) and the promotions that follow every scattered selection. Spec 6.4's estimate was about 1 ms for host reads in the worst case; at 1.04M the step takes 13 ms longer than at 262K. Q4's promotion policy and staged host selections are the levers.

## Selection statistics

`IdxSelect` counts each selected block by its distance from the query (spec 12). Shares of selected blocks:

| Run | < 4K | 4K–32K | 32K–256K | ≥ 256K |
|---|---|---|---|---|
| 32K prefill (docs) | 52.5% | 47.5% | | |
| 250K passkeys, prefill | 16.7–17.2% | 23.0–23.5% | 59.4–60.3% | |
| 250K passkeys, answer decode | 2.4–3.0% | 7.4–44.2% | 52.8–90.2% | |
| 1M passkey, prefill | 10.4% | 11.0% | 41.3% | 37.3% |
| 1M passkey, answer decode | 8.4% | 15.2% | 14.6% | 61.9% |
| Timing fill at 262K (random keys) | 3.2% | 11.1% | 85.7% | |

**Selection is not concentrated on recent tokens.** Spec 6.4 assumed it would be: recent tokens plus a stable set of older blocks, which promotion would keep in VRAM. Over these prompts most selections reach far back. Part of that is the prompt: the filler repeats the same documents, and repeated text draws attention to earlier copies (induction). An agent's context (a system prompt and tool list at the start, files read once) may concentrate more. Q4 should measure it on real agent sessions before tuning promotion. Until then, `1m` beyond the roll-out point is about half the speed of `256k`.

## Tests

`ctest` with the same tiers as Q2:

| Tier | Result |
|---|---|
| `unit` (-j4) | 188 / 188 passed, including `test_qmatmul` and the new planner tests `Qwen4Placement.*` |
| `cpu-model` (-j4) | 40 / 40 passed |
| `gpu` (-j1) | 69 / 69 passed |

The 17 `Qwen4Cuda*` tests:
- New in Q3:
  - `IndexerSelectsAtScale`: 70K blocks, with ties.
  - `IndexerTensorCoreScores`: ≤ 8.4·10⁻⁷ of the row maximum.
  - `CpuExpertPrecision`.
  - `DualMatchesCpuReference`: 0.000.
  - `ReducedBudgetWithinBands`: 6 GiB budget with 8,509 CPU experts, 0.000.
  - `HostKvIsExact`: 200 blocks rolled out and 47 promoted, bit-identical.
- `QsaCacheFormats` now covers NVFP4 and Q8.
- The Q2 tests are unchanged and still pass.

## Known limits, carried to Q4 or later

- **Prefill at depth is the slow part.**
  - The indexer scores every query against every pooled key with scalar FMAs. That is O(T × n_blocks) per chunk, with no GEMM.
  - The GDN recurrence runs token by token.
  - Spec Q4 has both: chunkwise GDN and chunked QSA.
- **`1m` mode reads its selection counts with a host sync** per QSA layer per pass once roll-out is near. Q4's staged host selections for `1m` prefill replace the direct reads during prefill.
- **Promotion in tests needs a narrow indexer.** With the real 512-block selection every storage block of a short prompt is selected on every pass, so `HostKvIsExact` uses a copy of the model with 16 blocks. The 1M passkey run promoted 97,824 blocks during prefill (the limit of 8 per layer and pass bound most chunks), and the timing runs at the limit on every step: promotion currently follows the scatter instead of reducing it (Q4: promotion policy).
- **No CUDA graphs for decode yet.** About 1,400 launches per token, which costs roughly 1–2 ms (Q4: decode fusion).
- **The GGUF's page cache is not dropped after upload** (spec 6.5). That is 20 GiB of page cache until the kernel reclaims it; Inkling does not drop it either.
- **`doli-calibrate --usage` counts routing on Doli itself.** The server-side aggregates that re-rank between requests (spec 6.2) are not wired yet; that is server work after V0.

## Decisions (taken 2026-12-18)

1. (c): Q8 rows with FP8 keys in `256k`, NVFP4 rows with FP8 keys in `1m`.
2. T3 in f32 by default.
3. Ship `qwen4-usage-doli.json` as the starting table.
4. Automatic split.
5. `1m` speed beyond the roll-out point accepted; promotion revisited in Q4.

## Decisions for you (as asked)

1. **K/V row format of `256k` and `1m` modes** (the spec 6.4 gate). Options:
   - (a) *Recommended:* **Q8 rows, FP8 indexer keys**, in both modes. It stays at the model's noise floor by every measure here.
     - Cost: 729 more experts on the CPU at 256K (2,192), and 2–3% decode speed (still 61 tok/s at 262K).
     - In `1m` mode, 3.6 GiB more pinned host RAM at full length (8.0 GiB).
   - (b) NVFP4 rows as specified: +0.3–0.7% perplexity, top-1 changes at 2–6% of positions, 11 of 16 cases outside the bands. The fastest and smallest.
   - (c) Q8 rows in `256k`, NVFP4 rows in `1m`, where host RAM and the Titan V's link favour smaller rows.

   Either way, the A/B tool (`doli-bench --ab`) can re-measure when the drafter changes the budget.
2. **T3 arithmetic.** Options:
   - *Recommended:* f32 by default, which is bit-identical to the CPU reference and the fastest at decode.
   - Alternative: three-level Q8 for prefill chunks once Q4 measures where it pays.
3. **Usage table for the server.** *Recommended:* ship `bench/calibration/qwen4-usage-doli.json` with the build, as the starting table, and let the server's aggregates replace it later (spec 6.2). Alternatively, calibrate on each machine at install time (about 3 minutes).
4. **Split of layers.** The planner gives the Titan V one layer more than spec 6.6 (17 instead of 16 at 256k, NVFP4). *Recommended:* keep it automatic; `--split` overrides. Once the drafter (Q5) takes room on the 3080 Ti, the same planner decides again.
5. **`1m` speed beyond the roll-out point.** Decode is 42.5 tok/s at 512K and 34 at 1.04M, because selections reach far back (61.9% beyond 256K in the 1M passkey answer). Spec 6.4 gives no rate for 1M. *Recommended:* accept for now and look at promotion again in Q4, measured on real agent sessions. The alternative is a larger VRAM window in `1m` mode, with more experts moved to the CPU.
