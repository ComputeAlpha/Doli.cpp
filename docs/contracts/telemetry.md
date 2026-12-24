# Telemetry wire format (version 1)

Status: **frozen 2026-12-08 (M1.6)**, together with `ipc.md`; drafted in M1.4. Producer: `doli-engine` (`engine/telemetry/`). Consumer: `doli-server` (Phase 2). Spec: 6.1–6.3. Changes after the freeze are additive only (new run-record fields, new metadata keys); the frame and ring layouts change only with a new `version`.

All integers and floats are little-endian. Structures have no padding. FP16 fields are IEEE half precision.

**Frame versions.** Every frame is 2,000 bytes and starts with the same 72-byte header (magic, `version`, …, `round_ms`). The body depends on the frame's own `version` field: version 1 is laid out for Inkling 2 Mini, version 2 (added 2026-12-18, Qwen4 spec 12) for Qwen4-35B-A3B. Readers select the layout by `version` and must skip (or reject) versions they do not know. Trace files and the ring keep `version` 1 and `frame_size` 2000 in their own headers: their geometry did not change, and they may carry frames of either version (one model per run, so one version per trace in practice).

## Token frame (version 1, 2,000 bytes)

One frame per generated token (one row of the forward pass that ran that token). Prompt tokens have no frames. Definition: `engine/telemetry/frame.h`.

| Offset | Field | Type | Meaning |
|---|---|---|---|
| 0 | magic | u32 | `0x464C4F44` ("DOLF") |
| 4 | version | u16 | 1 |
| 6 | flags | u16 | bit 0: Tier B fields valid; bit 1: token came from a speculative round |
| 8 | pos | i64 | position of the token this row ran |
| 16 | token | i32 | the token run at `pos` |
| 20 | next | i32 | the token picked from this row's output |
| 24 | mtp_len | u8 | draft length of the round (0: plain step) |
| 25 | mtp_accepted | u8 | drafts accepted in the round |
| 26 | mtp_row | u8 | row of this token within the round |
| 27 | t2_layers | u8 | layers whose experts were read from host memory |
| 28 | kv_host_blocks | u16 | global KV blocks in host memory |
| 30 | reserved | u16 | 0 |
| 32 | stage_ms | f32[7] | GPU time: prefix, pass 1, pass 2, pass 3, suffix, head; then host sampling time |
| 60 | hop_ms | f32[2] | hand-off time edge → core, core → edge (0 on one device) |
| 68 | round_ms | f32 | host wall time of the round this row belongs to |
| 72 | expert | u8[48][8] | routed experts of each layer visit, in routing order |
| 456 | gate | f16[48][8] | their routing weights (including the expert weights scale) |
| 1224 | router_entropy | f16[48] | entropy (nats) of the normalised router probabilities |
| 1320 | resid_norm | f32[48] | Tier B: L2 norm of the residual after each visit |
| 1512 | loop_delta | f32[2][12] | Tier B: L2 norm of the change of each core layer's output, pass 1 → 2, pass 2 → 3 |
| 1608 | attn_entropy | f16[8][24] | Tier B: attention entropy (nats, sink included) of each head on the 8 global-attention visits |
| 1992 | kv_rows | i64 | positions in the caches after this row |

Layer visit order (index 0–47): layers 0–5; layers 6–17 three times (passes 1, 2, 3); layers 18–23. The global-attention visits, in order, are visits 5, 11, 17, 23, 29, 35, 41, 47.

Notes:

- **Stage times** come from GPU global-timer stamps at stage boundaries. All rows of one forward pass carry the same stage times.
- **Hand-off time** runs from the end of the sending stage to the start of the receiving one. It compares two cards' timers through an offset calibrated when the session starts (±10 µs) and includes any host launch delay.
- **Tier B** is on every 16th token (configurable). In a verify chunk, all rows of the chunk carry it.

## Token frame (version 2, Qwen4, 2,000 bytes)

Qwen4-35B-A3B: 40 layers, each run once per token (visit = layer index, no loop); 30 Gated DeltaNet layers and 10 QSA (sparse attention) layers, 3, 7, …, 39 (QSA index q = layer / 4); 256 routed experts, top 8; 16 query heads. Definition: `TokenFrameV2` in `engine/telemetry/frame.h` (`as_v2()` / `from_v2()` view a `TokenFrame` as version 2 and back; the bytes are the same). Producer: `qwen4::CudaSession` (both cards and one card). The CPU configuration produces no frames (`doli-engine` reports telemetry off there).

| Offset | Field | Type | Meaning |
|---|---|---|---|
| 0–29 | header | | as version 1 (`version` = 2) |
| 27 | t2_layers | u8 | layers whose cold experts the GPU reads from host memory while decoding (`--cold t2`; 0 with T3) |
| 28 | kv_host_blocks | u16 | K/V row blocks (256 positions) of the 10 QSA layers in host memory (`1m`) |
| 30 | model | u16 | model tag: 1 = Qwen4-35B-A3B (version 1 has 0 here) |
| 32 | stage_ms | f32[7] | [0] first stage's layers (the Titan V on both cards; the card on one), [1] second stage's layers (the 3080 Ti; 0 on one card), [2] head (final mixer, LM head, top-k), [3] CPU expert (T3) time, [4] MTP draft time, [5] 0, [6] host sampling time |
| 60 | hop_ms | f32[2] | [0] hand-off stage 1 → stage 2 (0 on one card); [1] 0 |
| 68 | round_ms | f32 | as version 1 |
| 72 | expert | u8[40][8] | routed experts of each layer, in routing order (descending probability) |
| 392 | gate | f16[40][8] | their routing weights: softmax probability renormalised over the 8 (sum 1) |
| 1032 | router_entropy | f16[40] | entropy (nats) of the router's softmax over all 256 experts, in [0, ln 256] |
| 1112 | cold | u8[40] | how many of the layer's 8 experts are not resident in VRAM (run on the CPU, or read from host memory with T2) |
| 1152 | qsa_host_rows | u32[10] | selected K/V rows of each QSA layer read from host RAM (`1m` mode once blocks are rolled out; else 0) |
| 1192 | resid_norm | f32[40] | Tier B: L2 norm of the residual after each layer, over all 4 hyper-connection streams (8,192 values) |
| 1352 | attn_entropy | f16[10][16] | Tier B: attention entropy (nats) of each query head of each QSA layer, over the rows it attends to |
| 1672 | qsa_select | f16[10][4] | Tier B: share of the indexer-selected blocks within 4K, 32K, 256K positions of the token and beyond |
| 1752 | kv_rows_vram | i64 | K/V positions in VRAM, summed over the 10 QSA layers |
| 1760 | kv_rows_host | i64 | K/V positions in host RAM, summed over the 10 QSA layers |
| 1768 | reserved | u8[224] | 0 |
| 1992 | kv_rows | i64 | positions in the caches after this row |

Notes:

- **Stage times** come from GPU global-timer stamps: a stage's time runs from after its input is on the card (embeddings or the hand-off) to the end of its last layer; the head's from there to the end of the top-k. The hop runs from the end of stage 1's layers to the start of stage 2's (staging through host memory, the event wait and any host launch delay), compared through each card's offset to the host clock, calibrated when the session starts. All rows of one pass carry the same times.
- **CPU expert time** is the host time of the T3 calls (cold experts on the CPU) during the pass, summed over calls; it overlaps the GPU's work.
- **MTP draft time** is the host wall time of the `mtp_draft()` calls since the previous pass, reported on the rows of the verify that follows them; 0 on plain steps.
- **Router entropy** follows version 1's definition (entropy of the normalised router probabilities): for Qwen4 the router's softmax over all 256 experts, before the top-8 is taken.
- **Attention entropy** is that of each head's softmax weights over the rows the attention reads: the selected blocks' rows and the token's own (incomplete) block. Qwen4's QSA has no sink. At most ln(2,051) for 2,048 selected positions.
- **Selection shares**: each indexer block (4 positions) the token's indexer selected counts once, binned by the distance from the token to the block's first position (the bins of `doli-bench`'s selection statistics); the token's own block is not counted. They sum to 1, or are all 0 before the first block is complete.
- **kv_rows_vram / kv_rows_host** are filled on every frame (host bookkeeping) although they belong to Tier B in the spec. Host blocks hold full blocks; `kv_rows_vram + kv_rows_host = 10 × kv_rows`.
- **Tier B** as version 1: every 16th token (`--tier-b`), all rows of a verify chunk. `resid_norm` is 0 on frames without it.
- Speculative rounds and the generator's header fields (`next`, `flags`, `mtp_*`, `stage_ms[6]`, `round_ms`) are as version 1.

**Server readers (Q7).** The server reads both versions, choosing by the frame header's `version`, not by the trace header:

- **Run aggregates.** `run_aggregates` rows hold the version they came from: `loop_stats.frame_version`, and the shape of `expert_hist` (`visits` × `experts`: 40 × 256 for version 2). Version 2 rows replace the loop's `loop_delta` and `routing_overlap` with `tiers` and `qsa`, and use the version-2 stage names in `throughput_breakdown.ms_per_token`.
- **Merging across runs.** The first row's shape or version wins, and rows of another shape are skipped. The analytics endpoints filter by the served model by default (`model_id`), so a merge across models happens only when a client asks for one with `model_id=`.
- **Live frames.** `/api/live` frames carry `version` and the version's own fields.

## Trace file

`doli-engine --runs DIR` writes one directory per `generate` job, `DIR/<run_id>/`, holding `run.json` and `frames.trace`. The `run_id` is reported in the job's `done` event (`ipc.md`). `doli-run` writes the same pair. The metadata JSON holds `engine_build`, `mode` and `prompt_tokens`, and (`doli-engine`) `model`: the model's `hello` description (`id`, `architecture`, `file`, `quant`), which names the model behind the frames. Readers select the frame layout by each frame's `version`, not by the metadata. Layout:

| Offset | Field | Type |
|---|---|---|
| 0 | magic | char[8] `"DOLITRC\0"` |
| 8 | version | u32 (1; also for files of version 2 frames) |
| 12 | frame_size | u32 (2000) |
| 16 | meta_len | u32 |
| 20 | reserved | u32 |
| 24 | meta | `meta_len` bytes of JSON (engine build, mode, prompt length) |
| 24 + meta_len | frames | `frame_size` bytes each, to the end of the file |

The file is append-only while the run is in progress; a reader may see a partial last frame and should ignore it.

## Shared-memory ring

POSIX shared memory `/dev/shm/<name>`, created by the engine with mode 0600. The producer never blocks: if the consumer falls behind, old frames are overwritten.

```
RingHeader (64-byte aligned head):
  u32 magic      0x474E5244 ("DRNG")
  u32 version    1
  u32 frame_size 2000
  u32 capacity   slots
  ... padding to 64 ...
  u64 head       frames written so far (atomic)
RingSlot[capacity]:
  u64 seq        frame index + 1 when valid, 0 while being written (atomic)
  TokenFrame frame
```

- **Producer, frame i:** set `slots[i % capacity].seq = 0`, write the frame, set `seq = i + 1` (release), then `head = i + 1` (release).
- **Consumer, frame i:** read `seq` (acquire). If it is not `i + 1`, the frame was overwritten or not yet written. Otherwise copy the frame and read `seq` again; if it changed, the copy is torn and is discarded.

Reference reader: `telemetry::ShmRing::read`. `doli-engine --shm NAME` publishes the ring; frames go to the ring and to the run's trace file.

## Run record (`run.json`, version 1)

The run record lets `doli-replay` reproduce a run token for token. Fields:

| Field | Meaning |
|---|---|
| `prompt_tokens`, `output_tokens` | token ids |
| `sampling` | sampler settings and `seed` |
| `candidates` | top-k per position the sampler saw |
| `rounds` | draft tokens of every round, `[]` for a plain step; the first output token has no round |
| `mode`, `global_kv`, `ubatch` | engine shape |
| `engine_build`, `model`, `drafter` | provenance |
| `stop_reason`, `prefill_ms`, `generate_ms` | outcome |
| `version`, `id` | record version (1) and run id |
| `reused` | prompt tokens taken from the session (prefix reuse); optional, default 0 |
| `images` | `[{"pos", "rows", "key"}]`: image rows in the prompt; optional |

Replay is exact only with the same engine build, for records with `reused` 0. A record with `images` cannot be replayed from the record alone (`doli-replay` refuses it).

## Placement plan (JSON)

Reported by `doli-engine` in `status.plan` and in the JSON output of `doli-bench`:

```
{ "mode": "64k", "feasible": true, ["reason": "…" when not feasible,]
  "head": "edge" | "core",
  "core": DEVICE, "edge": DEVICE,
  "t2": { "kv_mib", "experts_mib", "pcie_mib_per_token", "kv_host_blocks": [layer, …] },
  "t3": "unused" }

DEVICE = { "index", "name", "sm", "free_mib", "reserved_mib",
           "weights_mib", "head_mib", "kv_mib", "scratch_mib", "staging_mib",
           "total_mib", "margin_mib",
           "layers": [layer, …], "t2_expert_layers": [layer, …] }
```

All sizes are MiB (rounded down). On a single device, `core` and `edge` name the same card.
