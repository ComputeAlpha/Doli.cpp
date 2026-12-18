# Q5 report: snapshots, parked sessions and the MTP drafter

Branch `engine-build/qwen4`, 2026-12-18. Spec: `docs/qwen4_spec.md` 8.2 (snapshots and rewind), 8.3 (parked sessions), 8.4 (MTP drafter). Nothing is committed; the changes are in the working tree for review.

## Exit criteria

| Criterion | Result |
|---|---|
| Rewind exact against a fresh prefill | **Bit-identical** (Δ 0) on one card, on both cards and on the CPU session. The generator test resumes from a snapshot inside the prompt and its output equals a fresh run cut at the same place |
| Parking exact | **Bit-identical** on one card, on both cards and on the CPU. The generator test parks a conversation, runs an unrelated one, resumes, and its output equals the uninterrupted run |
| Speculative output identical to plain decoding | **Identical** on every prompt and length measured (tests: draft 1 and 3; bench: 3 prompts × 256 tokens × lengths 1, 2, 3 and adaptive, on both cards and on the 3080 Ti alone) |
| `verify` / `commit` | `commit(k)` after `verify` leaves the session bit-identical to stepping the k tokens one by one (k = 1, 3, 8; one card and both) |
| Regressions | All 313 non-GPU tests and all 79 GPU tests pass (`-j1`), Inkling's included |

## What was built

- **Verify without writing state (8.4).** `gdn_conv` and `gdn_recurrence` take `write_state`. Verify keeps each GDN layer's pre-convolution rows and gates, and the indexer's raw keys. `commit(n_keep)` replays the convolution, norm and recurrence for the kept tokens only. It then cuts the n-gram history and the indexer's partial block back. No second forward pass is needed. The chunkwise GDN form was not needed (Q4 decision): replaying at most 8 tokens costs well under a millisecond.
- **The MTP block.** `MtpWeights` binds `blk.40` of the sidecar (`mtp-…-Q8_0.gguf`). It checks that the trunk's hyperparameters match.
  - In the CUDA session it runs as an extra QSA layer of the head stage, with its own cache and indexer. It takes the trunk's residual after layer 39 (all 4 streams) and the next token's embedding, and uses the shared LM head (llama.cpp's `graph_mtp`).
  - It catches up on every committed token in pieces of 256, so prefill keeps it current. With two cards the embeddings are handed to the head card along with the residual.
  - `MtpDrafter` (`graph/qwen4/mtp_drafter.h`) plugs it into the existing loop (`mtp/speculative`), which is unchanged.
- **Snapshots (8.2).** `snapshot()` holds the GDN and convolution state, the indexer's partial block, the n-gram history and the MTP input: **63 MiB**. Any position works, not only multiples of 4.
  - A snapshot stays valid until the session goes back below its position and writes again; `can_restore` tracks this with epochs.
  - Implemented in `qwen4::CudaSession` (one card or both) and `qwen4::FastCpuSession`.
- **Parking (8.3).** `park()` is a snapshot that also holds the K/V rows, indexer keys and pooled keys below its position (69 MiB at 36 tokens on the GPU). Restore re-allocates the KV blocks.
- **Generator** (`runtime/generator`, `SessionCacheOptions`):
  - **Choosing where to resume.** Each request picks the longest usable prefix from three sources: appending to the resident sequence; a snapshot from the ring (16 points, LRU) at or before the divergence point; or a parked sequence that the prompt extends.
  - **Snapshot points.** Prefill is cut at every 8,192 tokens and at `GenerateOptions::snapshot_at` (meant for the end of the system prompt and tool list), never inside an image. A snapshot is taken at each cut, at the end of the prompt and at the end of the turn.
  - **Retries.** The end-of-prompt point keeps the top 32 candidates, so an identical retried prompt prefills nothing: 8 ms against 215 ms in the test.
  - **Parking.** A request that keeps less than half of a resident sequence of ≥ 512 tokens parks it first. Up to 4 sequences fit in an 8 GiB budget, LRU.
  - **Records.** `RunRecord` gains `reuse_from` (`resident`, `snapshot`, `parked`) and `prefill_splits`. Replay cuts the prefill at the same places, so it stays exact.
  - **Other models.** Inkling's session returns no snapshot, so the generator falls back to the previous behaviour after the first try.
  - **Drafter reporting.** `spec_stats()` exposes the loop's measurements, and `drafter_pays()` is the 8.4 "disable at next start" signal. It turns false once 256 rounds are measured and plain steps stay fastest. The server shows it in Q7.
- **`doli-bench --mtp FILE --spec 0,1,2,-1`:** a speculative section with three chat prompts (code, a summary of 1,500 tokens of docs, prose). It prints tok/s, speed-up, acceptance, round costs, and `OUTPUT DIFFERS FROM PLAIN` if the speculative output diverges (counted as a failure).
- **Tests:**
  - `test_qwen4_sessions` (new, GPU) covers verify/commit, snapshots, parking, the MTP loop, drafting after a restore, and the generator's rewind, retry and parking. `BothCards` repeats the session checks (verify/commit, snapshots, parking, the MTP loop) on both cards.
  - `Qwen4Model.FastCpuSessionSnapshotsAndParking` covers the CPU session.

## Speed (`256k`, Q8_0 MTP block, 256 tokens per prompt, thinking off)

Speed-up is measured against plain steps **with the block loaded**. The no-MTP column is the same bench with no sidecar, run back to back.

**A, both cards.** The block takes 873 MiB on the 3080 Ti: 3,064 experts on the CPU instead of 2,309.

| Prompt | No MTP | Plain, block loaded | Draft 1 | Draft 2 | Draft 3 | Adaptive | Net (adaptive / no MTP) |
|---|---|---|---|---|---|---|---|
| code | 67.4 | 62.9 | 100.2 (acc 0.89) | 105.4 | 114.7 | 110.0 | **1.63×** |
| summary | 70.0 | 61.6 | 90.3 (acc 0.78) | 86.8 | 88.2 | 95.1 | **1.36×** |
| prose | 67.8 | 63.8 | 90.4 (acc 0.78) | 84.0 | 86.1 | 88.6 | **1.31×** |

**C, 3080 Ti alone.** 8,488 experts on the CPU instead of 7,766.

| Prompt | No MTP | Plain, block loaded | Draft 1 | Draft 2 | Adaptive | Net (adaptive / no MTP) |
|---|---|---|---|---|---|---|
| code | 69.5 | 56.5 | 79.3 | 91.9 | 89.4 | **1.29×** |
| summary | 61.9 | 53.4 | 68.1 | 64.7 | 67.8 | **1.10×** |
| prose | 61.5 | 53.9 | 78.2 | 76.0 | 73.0 | **1.19×** |

Round costs on both cards: plain 13.3 ms. Drafting takes 1.8–2.0 ms per token; the LM head alone reads 515 MB per draft step. Verify takes 15.7–17.3 ms for 2 tokens and about 24.6 ms for 4. Acceptance at one draft is 0.78–0.89; llama.cpp's MTP accepted 0.72 on the test prompt where ours accepted 0.69 at 3 drafts and 0.85 at 1.

GPUs are shared and noisy. The same Q8 setup measured 59–70 tok/s plain across three runs today; the ratios hold across runs.

## Findings

- **The drafter pays on one card too.** Section 17.4 expected it to cost more than it gains on one card, because its 873 MiB pushes experts to the CPU (resident decode share 0.62 → 0.50 on the 3080 Ti). Measured, adaptive drafting still wins: 1.10–1.29× net.
- **Adaptive is not always best.** On code, fixed 3 drafts beat adaptive (114.7 vs 110.0) because acceptance stays high. On prose, 1 draft beats it. Adaptive was within 5–10% of the best fixed length on every prompt.
- **The Q4_0 sidecar does not load.** Its block holds Q4_0 matmul weights (`hc_ffn_down_inject`, among others), and the CUDA matmul has no Q4_0 path. It would free about 400 MiB, about 240 experts back in VRAM.
- **Parking copies `1m` host rows.** In `1m` mode the session's host-resident K/V rows are copied into the parked snapshot as well. Spec 8.3 says they are not copied. That needs a per-session host region, which is out of Q5's scope (below).

## Decisions for you

1. **Drafter default per configuration.** **[decision 2026-12-18: as recommended]** Spec 17.4 says off by default on one card. *Recommended:* **on by default on A and C** (measured 1.31–1.63× and 1.10–1.29×), with the adaptive length; `drafter_pays()` reports when a workload does not pay. B (Titan V alone) is not measured yet; I propose measuring it in Q7 when the profiles are wired, and leaving it off until then.
2. **Q4_0 MTP block.** **[decision 2026-12-18: keep Q8_0]** *Recommended:* keep Q8_0, the only file that loads. A Q4_0 matmul kernel would gain about 240 resident experts, worth a few percent of plain speed. It would also likely cost acceptance, which is worth more. Revisit only if VRAM gets tighter (vision in Q6).
3. **Snapshot hint from the chat layer.** **[decision 2026-12-18: as recommended, Q6/Q7]** *Recommended:* in Q6/Q7 the chat renderer passes `snapshot_at` = the end of the system prompt and tool list for every request. Without it, rewinds land only on prompt ends, turn ends and 8,192-token points.
4. **CPU drafter (configuration D).** **[decision 2026-12-18: no CPU drafter]** `FastCpuSession` has snapshots and parking but no verify/commit, because no CPU MTP exists. On the CPU each verified token reads close to a full set of experts, so the gain is doubtful. *Recommended:* no CPU drafter; D runs plain.

## Not done here

- **`1m` parking without copying host rows** (8.3). It needs the session's host rows in a per-sequence region. For now they are copied, which is correct but uses more of the 8 GiB budget.
- **Drafter speed-ups not built:**
  - a reduced-vocabulary draft head (the LM head is most of the 1.8–2.0 ms per draft step);
  - merging the commit catch-up with the first draft step;
  - an MTP cache in a smaller format than the mode's.
  Each could be worth a few percent.
- **The server, `hello` capabilities (`rewind`, `parked_sessions`, `drafter`) and settings** are Q7. `bench/history.csv` rows for the speculative section follow when the bench writes them (the section prints only for now).
- **CUDA graphs** come next, after Q5, as decided in Q4.
