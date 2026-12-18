# Q4 report: Qwen4 performance

Branch `engine-build/qwen4`, on top of Q3 (uncommitted, together with Q3). Spec: `docs/qwen4_spec.md` 5.2, 6.3, 6.4, 13, 14 (Q4).

All speeds below were measured back to back against the Q3 binary on the same machine, in the same hour, with the embedder on the Titan V as usual. The Q3 binary runs `256k` with Q8 rows for the comparison (`--kv q8`, the format decided after Q3). The llama.cpp figures are Q0's (`docs/reports/q0-foundation.md`, b13415).

## Exit criteria

| Criterion (spec 13) | Result |
|---|---|
| Decode at `256k` (floor 47.3 tok/s at 256K, llama.cpp; expectation 70–90) | **Met: 76.0 tok/s** at 262,000 positions. Q3: 61.6. Empty: 80.6 (Q3 74.1) |
| Slowdown ≤ 1.5 ms per token from empty to 256K | **Met: 0.75 ms** (12.41 → 13.16 ms median). Q3: 2.73 ms |
| `1m` at 1M fill: ≤ 6 ms per token slower than empty | **Met: 3.2 ms** (12.30 → 15.51 ms, 64.5 tok/s at 1,040,000). Q3: 15.8 ms (34.4 tok/s) |
| `1m` below the roll-out point: within noise of `256k` | **Met**, slightly faster: 81.3 / 78.5 / 76.7 tok/s empty / 131K / 262K, against 80.6 / 77.2 / 76.0. `1m` keeps NVFP4 rows, so more experts fit in VRAM |
| Prefill ≥ 1,200 tok/s at any fill up to 256K | **Met: 1,334 tok/s at 250K**, 1,364 at 131K, 1,477 empty. These are eight 512-token chunks after a timing fill, both cards pipelined |
| A cold 256K prompt in under 4 minutes | **Met: 196.6 s** for 250,000 tokens (1,271 tok/s). Q3 with the same Q8 rows: 230.6 s (1,084) |
| Prefill beyond 256K (`1m`, reported) | 1,231 tok/s at 262K, 1,102 at 524K, 883 at 1.04M (eight chunks each) |
| Numerical agreement | `doli-validate --reference cpu --backend dual --mode 64k`: all 16 cases pass. `chat_multiturn` is again the worst case (Q2's router tie): likely 0.149, plausible 0.567. Every other case is ≤ 0.10 likely |
| Default-mode decision | Measured; **needs decision 1** |

## What was built

### Decode

- **Indexer scores for decode in one coalesced pass** (`idx_score8_kernel`).
  - Eight lanes share one FP8 key, so key reads are coalesced.
  - The four query heads stay in registers.
  - The kernel also builds a 4,096-bin histogram of the score keys.
- **Selection from the histogram** (`idx_select`, decode groups of up to 8 queries).
  - The histogram gives the bin holding the 512th score, so only that bin's keys are ranked exactly. That is a few hundred candidates instead of a radix pass over every block.
  - The work is spread over many CTAs: a bin pass, a candidate pass per 2,048-block chunk, a threshold pass, then a write pass per chunk.
  - Q3 had one block per query, which was bound by a single SM.
  - If the candidates overflow (many equal scores), the threshold pass falls back to a full radix over the scores.
  - The result is the same set in the same order as Q3's select: block order, ties to the earlier block. This is tested at 20K and 300K positions with ties and with all-equal keys.
- **Gated DeltaNet step** (`gdn_recurrence_kernel`).
  - One warp per (head, 32 value columns).
  - The state is staged in shared memory so its reads are coalesced, and the next token is prefetched.
  - Same arithmetic as Q2.
- **T3 lane for decode.**
  - Calls of up to 8 tokens no longer use a host callback and copies. A GPU kernel posts the MoE input and routing into a mailbox in mapped pinned memory.
  - A host thread pinned to its core polls the mailbox, runs `CpuExperts::apply` and writes a done word.
  - A GPU kernel waits on the done word and adds the result.
  - Prefill keeps the callback path.
- **Thread pool** (`backend/cpu/thread_pool`, shared with Inkling).
  - The stop flag is atomic, and workers are woken only when one is asleep.
  - An empty `parallel_for` on 16 threads went from 7.5 to 3.3 µs.

### Prefill

- **QSA attention on tensor cores** (`qsa_split_tc_kernel`, chunks of 16 or more queries).
  - The 8 query heads that share a KV head are the m side of an m8n32k16 MMA.
  - K and V are staged as exact FP16 parts:
    - F16 as is.
    - Q8 as a high and a low part.
    - NVFP4 K as scale × E2M1, with the row scale applied to the scores.
    - NVFP4 V as a high and a low part, scaled by a power of two.
  - Queries and probabilities are split high and low.
  - Every k-step goes into a fresh accumulator and is added in IEEE f32.
  - Error against the scalar kernel is ≤ 8.4·10⁻⁷ for all three formats (`QsaTensorCoreMatchesScalar`).
- **CPU expert kernel** (`cpu::matmul_rows`, shared with Inkling's CPU path and the CPU reference). Several tokens against one weight now run as a 4-row × 4-token register tile:
  - It covers row groups of 16 and token blocks of 16.
  - k runs in 256-float chunks, which keeps rows and inputs in L1.
  - The dequantized rows and packed inputs are 64-byte aligned, with a stride padded by one cache line. Unaligned 512-bit loads halve the FMA rate on Zen 5, and 8 KB strides map every stream to the same L1 sets.
  - A leftover group of three tokens is padded to four.
  - Each (row, token) sum keeps the one-token path's lane arithmetic and reduction, so the results are **bit-identical** (`Ops.MatmulTokenBlocksMatchOneTokenExactly`).
  - Single thread, 16 tokens per expert: 102 → 141 GFLOPS.

### `1m` mode

- **Promotion policy.**
  - Each block keeps a decayed selection count: score × 0.875 + this pass's selections.
  - Roll-out takes the VRAM block with the lowest score.
  - A host block moves up only when its score is at least 96 (about 12 selections per pass, sustained) and more than twice its victim's score. At most 2 move per pass.
  - Why: a swap moves a 256-row block each way, about 300 KB over PCIe for NVFP4 rows, while one host selection reads 4 rows (2.4 KB). A swap pays only after about 125 further selections of the block.
  - Q3's rule (any host block selected in the last pass, up to 8) moved 80 blocks per token under scattered selection. At 1.04M that is 54.9 tok/s, against 64.5 with no promotion at all.
  - The counts of all layers of a stage are fetched with one synchronisation per pass (Q3 had one per layer).
- **Staged host selections** (`cuda::kv_stage`, prefill chunks).
  - A claim kernel gives each distinct host row group (one indexer block) selected by a chunk's queries a slot.
  - A coalesced gather copies the claimed groups from mapped memory into a 16,384-row VRAM stage.
  - The selections are rewritten to virtual rows. Those resolve through block-table entries past the real blocks, which point into the stage.
  - The attention kernels are unchanged and read the same bytes, so the output is bit-identical (`HostKvIsExact` now also checks that rows were staged).
  - At 1M a 512-query chunk selects 28K host rows in its worst layer, only 4.4K of them distinct.

### Options instead of experiments

`Engine::Options` gains:
- `t3_threads`: the T3 pool, one pinned worker per physical core by default.
- `t3_spin_us`: the workers' spin before they sleep (200 µs).
- `t2_min_tokens`: below.

`doli-bench` takes `--t3-threads`, `--t3-spin-us` and `--t2-min-tokens`. Pinning:
- Each pool worker is pinned to its own physical core.
- The caller of a T3 call (the lane thread, or the CUDA callback thread in prefill) pins itself to the first core and works as worker 0.
- One lock keeps lane and callback calls from overlapping.

## Measurements

All runs are back to back with the Q3 binary. Decode is the median over 128 tokens, with two repetitions for `256k`; they agree within 0.3 tok/s.

**`256k` mode, Q8 rows, FP8 keys:**

| Fill | Q3 decode | Q4 decode | Q4 prefill (8 × 512 after the fill) |
|---|---|---|---|
| 0 | 74.1 | **80.6** | 1,477 |
| 131,072 | 68.4 | **77.3** | 1,364 |
| 262,000 / 250,000 | 61.6 | **76.0** | 1,334 |
| 32K prompt | | | Q3 1,417 → **Q4 1,615** |
| 250K prompt | | | Q3 230.6 s → **Q4 196.6 s** |

Q3's binary measured depth prefill as one chunk, with one card idle half the time (836 / 698 / 641 tok/s), which is why the prompt rows are the like-for-like ones.

**`1m` mode, NVFP4 rows, FP8 keys:**

| Fill | Q3 decode | Q4 decode | Host rows read per token | Q4 prefill |
|---|---|---|---|---|
| 0 | 75.3 | **81.3** | | |
| 131,072 | 68.7 | **78.5** | | |
| 262,000 | 62.0 | **76.7** | | 1,231 |
| 524,288 | 42.4 | **68.7** | 10,076 (Q3 5,901, with 4,950 promotions) | 1,102 |
| 1,040,000 | 34.4 | **64.5** | 15,183 (Q3 12,355, with 5,120 promotions) | 883 |

Under the timing fill's scattered selection, Q4 promotes nothing, so it reads more rows from host memory and is still almost twice as fast. Q3's eager promotions cost more than the reads they saved. Before staging, depth prefill measured 994 (524K) and 777 (1.04M) tok/s.

**Where the decode time went (262K, `256k`, nsys):**

| Per step | Q3 | Q4 |
|---|---|---|
| Indexer scoring + select, Titan V, per QSA layer | 215 + 184 µs | 30 + 73 µs with the one-block histogram select. The many-CTA select then took decode at 262K from 74.0 to 75.7 tok/s (not profiled separately) |
| Wait for the CPU's experts after the resident ones (3080 Ti) | 2.2 ms (median 40 µs, p99 1.2 ms) | median 5.6 µs, mean 35 µs |
| GDN recurrence per layer | 29–51 µs | 16–23 µs |
| Kernels per step | 7.1 ms per card | 7.0 (3080 Ti), 5.2 (Titan V) |
| Launch gaps under 20 µs | | 0.63 + 0.52 ms (≈ 1,400 launches) |

**Where the prefill time goes (250K, 8 × 512 tokens, kernel time per card):**

| | Titan V (layers 0–15) | 3080 Ti (16–39) |
|---|---|---|
| GEMMs (`gemm_tc` + `gemm`) | 1,538 ms | 1,449 ms |
| QSA attention (tensor cores) | 392 ms | 252 ms |
| Indexer scoring + select | ~185 ms | ~170 ms |
| GDN recurrence + convolution | 161 ms | 154 ms |
| Total kernels | 2,446 ms | 2,239 ms |
| Idle | 450 ms (waiting for the 3080 Ti stage) | 675 ms (563 ms of it waiting for T3) |

The Titan V's stage, with all experts resident, sets the pace. Without the T3 wait, the 3080 Ti would finish its share in less time than the Titan V.

## Not built, with the measurements behind it

- **Chunkwise GDN prefill.**
  - The exact sequential recurrence is 5% of prefill kernel time on each card (7% with the convolution).
  - A chunked form would at best give back most of that 5%. It would also bring a second numerical path for the delta rule.
  - Speculative verification (Q5) runs at most 8 tokens, where a chunked form gains nothing.
  - The faster sequential kernel above was built instead.
- **Chunked QSA** (one pass over the union of a chunk's selections).
  - Consecutive queries overlap heavily: within a 512-query chunk at 1M, 16 queries touch about 900–1,100 distinct indexer blocks (512 each), and all 512 touch 1,150–2,600.
  - But below 256K the attention costs the same at any depth (Titan V 392 ms at 250K against 364 ms empty, 8 chunks). The rows a chunk touches stay in L2.
  - Its upside is the 1M case, where the Titan V's attention grew from 364 to 1,275 ms. That growth came from host reads, which the staging above addresses directly.
- **Decode fusion and CUDA graphs.**
  - About 1,400 kernel launches per step leave 1.1 ms of launch gaps (8% of the step).
  - The four `hc_*` kernels take 0.55 ms (3080 Ti) and 0.47 ms (Titan V) of kernel time; fusing them would save little beyond their gaps.
  - Graphs need every position-dependent kernel to read the position from device memory: rope, K/V store, pooled keys, select, attention, GDN and the T3 mailbox sequence. That is a refactor across all of Q2–Q4's kernels (decision 3).
  - The matvecs, 70% of decode kernel time, already run at 880 GB/s on the 3080 Ti, so decode is close to the weights' read time.
- **Cold-expert prefill policy.**
  - Built and measured, off by default: `t2_min_tokens`.
  - The cold experts that a chunk routes to at least N tokens run on the GPU from mapped memory; the CPU skips them (`CpuExperts::apply(skip_min_tokens)`).
  - It halves the CPU's work, but prefill moves only 1,477 → 1,482–1,496 tok/s (N = 24–64), within noise. N = 10 is slower (1,316): zero-copy reads stall the GEMMs.
  - The reason is the Titan V stage's pace (above). Faster cold experts on the 3080 Ti change nothing until the Titan V's GEMMs get faster or the split moves.
  - The faster CPU kernel (above) is in either way: it is bit-identical and cuts the CPU's time by 8% per chunk.
- **A larger stage for host selections.** Four times larger (65,536 rows) left almost nothing in place at 524K, but measured 1,082 / 898 tok/s against 1,102 / 883, within noise, for 16–24 fewer resident experts. It stays at 16,384 rows.

## Tests

| Tier | Result |
|---|---|
| `unit` (-j16) | 189 / 189 passed (new: `Ops.MatmulTokenBlocksMatchOneTokenExactly`) |
| `cpu-model` (-j2) | 40 / 40 passed |
| `gpu` (-j1) | 70 / 70 passed |

New or extended in Q4:
- `IndexerTensorCoreScores` runs at 20K and 300K positions. At each it checks decode groups of 1 and 8 through the histogram select (scores ≤ 1.4·10⁻⁷ of the row maximum). It also checks the block set, block order, the 4-row groups, the trailing rows, `n_sel`, the cleared histogram, and the all-equal-keys overflow fallback (ties to the earliest blocks).
- `QsaTensorCoreMatchesScalar`: F16, Q8 and NVFP4, reversed block tables, short selections; ≤ 8.4·10⁻⁷.
- `HostKvIsExact` now also requires staged rows (107,860 staged) and stays bit-identical.
- `Qwen4Placement.FirstStageTakesWholeLayersThenRanksExperts` and `FixedSplitAndErrors` (Q3 planner, written in Q4).
- `Ops.MatmulTokenBlocksMatchOneTokenExactly`: the tiled CPU path against one token at a time, bit for bit. It covers F32 and Q4_K, n_in 40–2,048, 3–37 rows, 2–35 tokens, and input strides that alias in L1.

The thread-pool and CPU-matmul changes are shared with Inkling: its unit and model tests are in the tiers above and pass.

## Known limits, carried on

- **The Titan V sets the prefill pace.** Its expert GEMMs run at about 15 TFLOPS effective (around 16 tokens per expert); dense ones at about 30. A GEMM redesign for sm_70, or a split chosen for prefill, is the next prefill lever. It is not needed for the targets.
- **Indexer scoring is O(n) per prefill query.** At 1.04M it is about 0.7 s per card per 4,096 tokens, and the main reason `1m` prefill falls to 883 tok/s. It runs at about 12% of the Titan V's tensor peak.
- **Launch gaps in decode**: 1.1 ms per step (decision 3).
- **Expert placement depends on the embedder.** The planner reads free memory, so cold experts vary by run (2,189–2,332 in `256k` today). The run-to-run spread in this report includes that.
- **Selection statistics are synthetic.** The timing fill's keys are not real text. The real-text promotion behaviour was seen only in `HostKvIsExact` (56 promotions in 6.5K tokens) and in Q3's passkey runs.

## Decisions (taken 2026-12-18)

1. **Default mode per interface.** Doli's chat uses `256k` (Q8 rows); the VS Code agent and any agent or API interface (`/v1/chat/completions`) use `1m` (NVFP4 rows). This is for Q7's model profiles.
2. The T2 share for prefill stays built and off; revisit in H1.
3. CUDA graphs for decode come as a separate step after Q5.
4. Chunkwise GDN and chunked QSA are not needed.

## Decisions for you (as asked)

1. **Default mode.**
   - Below the roll-out point, `1m` decodes slightly faster than `256k` (81.3 / 78.5 / 76.7 against 80.6 / 77.2 / 76.0 tok/s): NVFP4 rows leave room for about 530 more resident experts.
   - It also carries the NVFP4 quality cost you chose to avoid for `256k`: KL 2.5–3× Q8's, +0.3–0.7% perplexity (Q3 report).
   - Past 218K it keeps working where `256k` stops.
   - Options:
     - (a) Keep `256k` (Q8) as the default and `1m` opt-in. Recommended: quality first, and 256K covers the agent sessions measured so far.
     - (b) Make `1m` the default for its headroom and slightly higher speed.
     - (c) A `1m` variant with Q8 rows (about 1.3 GiB fewer resident experts and 8 GiB of pinned host RAM at 1M, per Q3), to measure before deciding.
2. **Cold-expert prefill policy.** The T2 share (`t2_min_tokens`) is built but off: no gain while the Titan V paces prefill.
   - (a) Keep it off, and revisit in H1, where a single card has far more cold experts. Recommended.
   - (b) Remove it.
3. **CUDA graphs for decode.** About 1.1 ms per token (8%) is launch gaps.
   - The work: every position-dependent kernel reads the position from device memory, plus graph capture per stage, with the `1m` host decisions kept between graphs.
   - (a) Do it as a separate step after Q5. MTP verification changes the decode shape, so capture once for both. Recommended.
   - (b) Do it now, before H1.
   - (c) Not at all.
4. **Chunkwise GDN and chunked QSA.** Not built, for the reasons above.
   - (a) Accept, and mark both "not needed" in the spec. Recommended.
   - (b) Build chunked QSA anyway for `1m` prefill. The likely gain is under 10% at 1M, and none below 256K.
