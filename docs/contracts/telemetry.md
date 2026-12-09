# Telemetry wire format (version 1)

Status: **frozen 2026-12-08 (M1.6)**, together with `ipc.md`; drafted in M1.4. Producer: `doli-engine` (`engine/telemetry/`). Consumer: `doli-server` (Phase 2). Spec: 6.1–6.3. Changes after the freeze are additive only (new run-record fields, new metadata keys); the frame and ring layouts change only with a new `version`.

All integers and floats are little-endian. Structures have no padding. FP16 fields are IEEE half precision.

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

## Trace file

`doli-engine --runs DIR` writes one directory per `generate` job, `DIR/<run_id>/`, holding `run.json` and `frames.trace`. The `run_id` is reported in the job's `done` event (`ipc.md`). `doli-run` writes the same pair. The metadata JSON holds `engine_build`, `mode` and `prompt_tokens`. Layout:

| Offset | Field | Type |
|---|---|---|
| 0 | magic | char[8] `"DOLITRC\0"` |
| 8 | version | u32 (1) |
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
