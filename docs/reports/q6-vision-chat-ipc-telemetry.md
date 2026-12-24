# Q6 report: Qwen4 vision, the engine chat module, IPC revisions and telemetry v2

Branch `engine-build/qwen4`, 2026-12-18. Spec: `docs/qwen4_spec.md` 9 (chat module, structured events, `hello`), 11 (vision), 12 (telemetry). Nothing is committed; the changes are in the working tree for review.

## Exit criteria

| Criterion | Result |
|---|---|
| Additive contract revisions written | `docs/contracts/ipc.md`: new section "Revision 2026-12-18 (Q6)", protocol still 1. `docs/contracts/telemetry.md`: new section "Token frame (version 2, Qwen4)"; v1 stays frozen |
| 1-hour soak over IPC with no leak | Met. Over 3,605 s (dual configuration, `256k` → `64k` → `256k`), the soak ran 1,990 generations (159,653 tokens) with no failures: 80 image chats, 123 tool turns with 184 valid calls, 163 changed-question turns, 148 cancels, plus 1,447 embeds and 949 reranks. Prefix reuse was resident in 568 cases and from a snapshot in 754. From the first window to the last, engine anon memory went 1,522 → 1,386 MiB, fds stayed at 67, and aux RSS went 2,325 → 2,229 MiB. VRAM is flat within each mode; see Findings for the step at mode switches. |
| Regressions | Met, with one flake. Non-GPU tests: 330/330 (`ctest -LE gpu`). GPU tests: 92/93 (`ctest -L gpu -j1`). `InklingEngine.TelemetryFramesAreFilledAndHarmless` failed once and then passed 6 reruns on its own. Inkling code is unchanged (no diff under `inkling2_loop`); see Findings. |

## What was built

### Chat module and structured events (spec 9)

- **`engine/chat/`** (new module) owns each model's prompt format: rendering, the output parser, the tool-call grammar, stop tokens, the image token and the reasoning values. `make_format(architecture)` picks Inkling 2's or Qwen4's.
  - Qwen4's parser splits the output into reasoning, text and tool calls (`<tool_call><function=…><parameter=…>`). It checks calls against the declared tools: an undeclared tool or malformed syntax gives `valid: false` with the raw text kept.
  - Qwen4's grammar is a character-level state machine over the call syntax. It checks tool and parameter names, requires JSON for non-string parameters, and allows nothing but `</tool_call>` after `</function>`.
  - Inkling's parser is ported from the server's `output_parser` (the server's copy is removed in Q7).
- **`doli-engine` serves either model.** `tools/llm_backend.{h,cpp}` holds the per-model parts (`InklingBackend`, `Qwen4Backend`), chosen by the file's `general.architecture`. `--profile` and `--usage` are new arguments.
- **`hello`** adds `model`, `modes`, `chat_format`, `capabilities`, `layout`, `configuration`, `devices` and `image`. **`status`** adds `session_cache` and `drafter_stats`. **`render`** returns `prefix_ends`, where the engine keeps its snapshots (Q5 decision 3).
- **`generate` with `events: "structured"`** sends `delta` events (reasoning / text / tool-call name / tool-call arguments) instead of `token` events. `done` then carries `message` (`reasoning`, `text`, `tool_calls`). `done` also gets `reused_from` (resident, snapshot or parked).

### Qwen4 vision (spec 11)

- **Encoder** (`engine/vision/`): Qwen4's `qwen3vl_merger` tower, alongside Inkling's, on the CPU in FP32. It matches llama.cpp b13415's mtmd:
  - **Resize:** llama.cpp's size policy (round-half-even to multiples of 32, 8 to 2,116 tokens by default, the long-edge limit), then a Pillow-exact bicubic resize.
  - **Embedding:** the two temporal patch kernels summed, a learned 48×48 position grid resized bilinearly, and patches kept in 2×2 merge order.
  - **Blocks:** 27 blocks with 2D rotary positions, then post-LN and the merger MLP.
  - **Exact rounding paths:** ggml's FP16 GELU table, and llama.cpp's CPU flash-attention order (FP16 K/V, 64×64 tiles).
- **Agreement with llama.cpp's encoder** (cosine per output token, `test_vision`): grids identical on every image. Mean cosine ≥ 0.9995 on every image; every token of 6 of the 7 images at ≥ 0.9999.
  - The exception is the 640×488 photo: 13 of 300 tokens fall below, with a minimum of 0.901. Those tokens sit next to an activation channel above 1e4, where any rounding difference grows.
  - llama.cpp's own encoder disagrees with itself there just as much: flash attention on vs off gives a minimum of 0.9975 on the photo.
  - The test gates mean ≥ 0.9995, ≥ 95% of tokens ≥ 0.9999 and min ≥ 0.85.
- **M-RoPE image positions in the language model** (`graph/qwen4/positions.h`, all three sessions). Image row i takes (t, h, w) = (q0, q0 + i / grid_w, q0 + i % grid_w). The running position then moves on by max(grid_w, grid_h), as mtmd does; text keeps its slot positions until the first image.
  - A pooled indexer key is rotated to its block's first member, as llama.cpp's `new_pool_pos` does.
  - The CUDA rope kernels read the per-slot positions from mapped host memory only once an image is present. Text-only decoding runs unchanged.
  - Positions are kept across snapshots, rewind, parking and the MTP drafter.
- **End to end against llama.cpp b13415** (`test_qwen4_vision`; new oracle `eval/oracle/llamacpp-b13415-qwen4-vision/vision_generations.json`, CPU-only capture, reasoning off). 5 image prompts, 176 teacher-forced steps:

| Image rows and positions | Flips (decisive, oracle led by ≥ 1 nat) | Mean \|Δlogp\| of the oracle's pick | Worst likely / plausible |
|---|---|---|---|
| Doli's encoder, grid (M-RoPE) | 2 (1) | 0.044 | 1.36 / 4.88 |
| Doli's encoder, sequential positions | 7 (3) | 0.063 | 1.73 / 3.66 |
| llama.cpp's own image rows, grid | 5 (3) | 0.055 | 1.99 / 5.03 |

  - The grid positions agree clearly better than sequential ones, so the scheme is right.
  - The remaining per-step deviation is Qwen4's sensitivity to rounding (Q1 decision 1): llama.cpp's own image rows through the same session agree no better. The one decisive flip (margin 1.1 nats) appears with either encoder.
  - The test gates the scheme (grid beats sequential by ≥ 1.25× on mean |Δlogp| and on flips). The bands are reported.
- **Other checks:**
  - On each card, the CUDA session with an image matches the CPU reference (worst plausible 0.001); dropping the grid moves log-probs by 3.5 nats.
  - An image prompt gives the same greedy output after a rewind, after park and restore, and with the MTP drafter (acceptance 0.57).
- **Over IPC:** `doli-engine` loads the Qwen4 mmproj next to the model. A 640×488 photo encodes in 1.4 s and is described correctly. The follow-up turn with the image resent reuses 407 of 424 tokens: the image is cached by content, and decode runs at 80 tok/s.
- **Encode time** (CPU, wall time): photo 640×488 (300 tokens) 1.31 s at 6 threads / 0.90 s at 16. **1920×1080 screenshot (2,040 tokens) 20.6 s at 6 threads / 11.3–12.7 s at 16.** llama.cpp's CPU encoder takes 17.3 s / 9.8 s for the screenshot. About 55% of our time on it is attention (8,160 patches, full attention, 27 blocks).

### Telemetry frame version 2 (spec 12)

- **`TokenFrameV2`:** 2,000 bytes. The header is the same as v1 plus a model tag at offset 30. The body holds:
  - routing for 40 layers, router entropy, cold experts per layer, and per-QSA-layer rows read from host RAM;
  - Tier B: residual norms, QSA attention entropy (10 × 16) and selection shares (< 4K, < 32K, < 256K, beyond);
  - KV rows in VRAM and in host RAM.
  Rings and trace files are unchanged; readers pick the layout from each frame's `version`. The layout and definitions are in `telemetry.md`.
- **Capture in `qwen4::CudaSession`** (one card or both):
  - stage times from GPU timer stamps (first card, second card, head), the hop between cards, T3 (CPU expert) time and MTP draft time;
  - frames for steps and verify rows, trimmed by `commit`.
  The CPU configuration reports telemetry as unsupported (`hello`, no frames).
- **Checks:**
  - Logits and top-k are bit-identical with telemetry on and off.
  - Expert ids, gates and entropy match the router logits traced in the same run (235 visits).
  - Cold counts match the plan's residency, and Tier B arrives at its cadence.
- **Overhead** (`doli-bench --telemetry-ab 6`, 256k, fill 4,096, both cards, quiet machine, 1,200 steps each way): **+0.10% (medians), −0.12% (trimmed means)**. The 3080 Ti alone: −0.4% to −0.6% pooled, on a busy machine. Target ≤ 1%: met.

### Tests and tools

- New tests:
  - `test_chat` (8);
  - `Qwen4Positions.ImagesFollowMtmd`;
  - `Qwen4Model.ImageRowsTakeMropePositions` (CPU, bit-exact fast vs reference);
  - `Qwen4CudaModel.ImageRowsMatchCpuReference`;
  - `Qwen4Sessions.ImagePositionsSurviveRewindAndDrafting`;
  - `test_qwen4_vision`;
  - Qwen4 vision tests in `test_vision`;
  - telemetry tests in `test_telemetry`, `test_qwen4_cuda` and `test_qwen4_sessions`;
  - **`test_contract_qwen4`**: the LLM contract cases on Qwen4 plus hello fields, a structured tool-call turn and its follow-up, and a changed question resuming from the snapshot. 9/9 pass: load 5.9 s, cancel to `done` 32 ms, kill -9 to ready 6.6 s, turn 2 reuses 245 of 279 tokens, the changed turn reuses the 184-token stable prefix from its snapshot.
- `bench/oracle/capture_vision.py`:
  - new `--effort` option;
  - b13415 compatibility: `/apply-template` and `/completion` use different media markers, and `off` needs `enable_thinking: false`.
- `bench/oracle/mtmd_dump.cpp` gains `--image-max-tokens`, `--no-fa` and grid output.
- `bench/soak/soak.py` drives Qwen4: message-level chats with structured events, tool turns with the tool's answer, changed-question turns, images, and `64k` ↔ `256k` switches. The aux role is now optional.

## Findings

- **`~/doli-investigation/llama.cpp-patched` is b12776, not b13415.** The vision work used b13415's release source (downloaded to the session scratch space) and the prebuilt b13415 libraries. The position scheme and the n-gram, pooling and tail rules for images were re-checked in b13415: they are as implemented.
- **llama.cpp caps Qwen4 images at 2,116 tokens by default**; the model supports 4,096. Larger images are resized down, not rejected. Doli does the same: `hello.image.max_tokens` = 2116, `oversize: "resized"`. A 1920×1080 screenshot (2,040 tokens) fits under the cap.
- **b13415's CPU matmul keeps activations in FP32 against F16 weights in the vision tower**, unlike the text model's 8-bit activation rounding. Emulating rounding there made the encoder 100× worse.
- **Readers outside the engine that need frame v2 in Q7:**
  - `server/telemetry/analytics.cpp` checks only the trace header version, so it would misread v2 frames as v1.
  - `server/telemetry/live.cpp` reads v1 fields without checking the version.
  - `web/src/telemetry/frames.ts` rejects v2 (fails loudly).
- **VRAM steps at mode switches but does not grow within a mode.** In `256k` it held at 19,974 MiB, in `64k` at 20,394 MiB, and back in `256k` at 20,198 MiB. Each value is flat for its whole 20-minute window. The +224 MiB after the round trip looks like the CUDA allocator keeping blocks from the `64k` layout, not a per-request leak. Q7 should check that repeated switches don't stack up (a switch-only soak), since the server profiles will switch modes more often.
- **One GPU test flake:** `InklingEngine.TelemetryFramesAreFilledAndHarmless` failed once in the full GPU run and passed 6 reruns on its own. The log was overwritten, so the failing assertion is unknown. It is likely timing on the shared cards; watch for it in Q7.

## Decisions for you

**Decided 2026-12-24:** all four as recommended: the image cap stays at 2,116 tokens; the GPU vision encoder is ported in Q7, with 16 encode threads until then; the vision gate stays on the position scheme; no telemetry on the CPU configuration.

1. **Qwen4 image cap: 2,116 tokens (llama.cpp's default) or 4,096 (the model's limit)?** 4,096 costs about 4× the encode time of a 2,116-token image, because attention grows with the square of the patches. It also takes more context. Recommendation: **keep 2,116**. It covers a 1080p screenshot at full resolution.
2. **A GPU vision encoder for Qwen4.** A 1080p screenshot takes 11–21 s on the CPU before prefill starts, which is too slow for the VS Code agent's screenshots. Recommendation: **port the encoder to CUDA in Q7** (on the 3080 Ti, before prefill; attention is most of the time), and until then encode with 16 threads instead of 6, since nothing else runs during encoding.
3. **Vision agreement criterion.** The end-to-end check gates the position scheme (grid vs sequential) and reports the per-step bands, as Q1 decided for text. The encoder gate allows a few tokens below 0.9999 where llama.cpp itself is unstable. Recommendation: **accept**.
4. **No telemetry on the CPU configuration** (no frames, `capabilities` says so). Recommendation: **accept**; add it later only if CPU-only users need the dashboards.

## Not done here

- Server and web changes: profiles, the V0 endpoint on structured events, removing the server's output parser, and readers for frame v2. These are Q7.
- Measuring configuration B (Titan V alone) for the drafter: Q7, per the Q5 decision.
- The GPU vision encoder (decision 2).
- The 8-hour soak and the install-check rerun stay deferred as planned (to about 2026-12-26).
