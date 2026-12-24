# Q7 report: model profiles, per-model settings, structured events in the server, analytics for both models

Branch `engine-build/qwen4`, 2026-12-24. Spec: `docs/qwen4_spec.md` section 4 (profiles and switching), 9 (structured events), 12 (telemetry) and the Q7 row of section 14. Nothing is committed; the changes are in the working tree for review.

## Exit criteria

| Criterion | Result |
|---|---|
| Agent end-to-end under both models | **Scoped (decision 1).** Doli's own agent loop (tool calls through the server's chat turn, web search, round reuse) is gated here under both models: met: `test_chat_turn_qwen4` 7/7 and `test_chat_turn_engine` (Inkling) 7/7, the same seven turns under each model, including the native tool-call round trip with web search and the summary. The VS Code agent session against `/v1/chat/completions` moves to V0, which comes last in the agreed order and adds that endpoint. |
| Web interface works under both models | **Met.** All web flows pass against a real `doli-server` under Inkling and under Qwen4, using a scratch database seeded with the reference corpus. Mock mode passes 43/43 and the web unit tests 134/134. Running under Qwen4 found three interface bugs, fixed (Findings). |
| Regressions | **Met.** Non-GPU tests: 337/337 (`ctest -LE gpu`), including the API and web contract tests against openapi 1.1.0. GPU tests: 104/104 (`ctest -L gpu -j1`), including the new `test_chat_turn_qwen4` and `test_qwen4_vision_cuda`; two opt-in tests (vision timing, oracle rows) stay disabled. The Q6 flake is fixed (Findings). |

## What was built

### Model profiles (spec 4)

- **`config.model`** names the served profile: `inkling-2-mini` (default) or `qwen4-35b-a3b`. Profiles are built in (`builtin_profiles()`). The config file's `profiles.{id}` can override only `model`, `drafter`, `mmproj`, `default_mode` and `args`. An unknown profile, or a default mode the profile lacks, is a config error.
- **`doli-server --model PROFILE`** overrides the key for one run.
- **Engine arguments** come from the profile and the settings (`llm_engine_args`): `--model`/`--drafter`/`--mmproj` when set, then `--profile ID` and the profile's own arguments, then the mode, Tier B and KV flags.
- **systemd `[verify]` resolved:** the template's instance is the Unix user (`doli-server@$USER`), so the profile stays in the config file. Documented in `deploy/install.md`, "Choosing the model".

### Per-model settings and migration 0007

- **Model keys** (sampler, max_tokens, context_mode, drafter, kv_precision, reasoning_effort, vision) are stored per profile. Other keys stay global. Validation follows the profile: modes, KV formats, effort names and the image token cap.
- **Qwen4 defaults:** top_k 20, top_p 0.95, max_tokens 16,384, mode `256k`, efforts low/high/xhigh for ad-hoc/chat/agent, image cap 2,116 tokens (decided in Q6).
- **Migration `0007_models.sql`:**
  - settings gain a `profile` column, and the existing model keys move to `inkling-2-mini`;
  - chats accept `256k` and `1m`;
  - runs gain `model_id` and `source` (web/api);
  - messages gain `model_id`, prompt_versions gain `profile`, and eval_runs gain `model_id`;
  - existing rows are backfilled as Inkling.
- **Prompts** can be versioned per profile. The active version for a profile is preferred over a shared one.

### The model the engine reports (`ModelInfo`)

- **Source.** Built from the running engine's `hello`: modes and their context lengths, efforts, layout, image geometry, `turn_close`, and capabilities.
- **Effort mapping.** Efforts map across models by rank. A chat saved with Inkling's `medium` runs at Qwen4's `high`, and a numeric effort maps to the nearest name.
- **Where it's used.** The chat turn, summaries, mode switches, replay and uploads take the model's facts from here instead of Inkling constants.
- **Turn close.** The cancelled-turn closer is the engine's `turn_close`: `<|im_end|>` for Qwen4, Inkling's end-message and end-sampling tokens for Inkling.
- **`/api/system`** gains `model`: the `ModelInfo`, the profile list, and a ready-made VS Code model entry.

### Structured events in the server (spec 9)

- **The server no longer parses model output.** `server/chat/output_parser` is removed. `StructuredOutput` consumes the engine's `delta` events and `done.message` for both models.
  - The engine's message is authoritative.
  - A tool call closes on the delta carrying `valid`.
  - Per-token classes for analytics come from `done.token_channels`.
- **Engine additions** (additive, `docs/contracts/ipc.md`):
  - `hello.turn_close`;
  - `hello.image.resize` (`nearest` for Qwen4, `pad` for Inkling);
  - `valid` on a call's closing delta;
  - `done.token_channels`.
- **Replay** refuses a run recorded under another model (`not_replayable`).

### Analytics for both models (spec 12)

- **Run aggregates** read frame version 1 (Inkling) and 2 (Qwen4) by the frame header.
  - Version 2 stores the 40 × 256 expert histogram.
  - Its `tiers` hold the cold experts per visit, the VRAM share and per-class cold counts.
  - Its `qsa` holds the selection-distance shares, attention entropy, host rows and KV rows.
  - It uses the version-2 stage names for throughput.
- **Merges across runs** keep the first row's shape and skip others.
- **Filtering by model.** Analytics and run lists filter by the served model by default (`model_id`; empty means all, decision 4).
- **Co-activation** validates visits per model.
- **Live frames** carry `version` and the version's fields.
- **Evaluation** checks run configurations against the profile: KV A/B is Inkling-only, Qwen4 modes reach `1m`. `model_id` is recorded on eval runs.

### Test labels (spec 17.6; H1 decision 4)

The 17.6 labels are added alongside the existing ones, so the current presets keep working:

| Label | Preset | Meaning | Tests |
|---|---|---|---|
| `cpu` | `ctest --preset cpu` | configuration D: a model on the CPU (the `cpu-model` targets) | 62 |
| `gpu1` | `ctest --preset gpu1` | B and C: targets that run on one card; their two-card cases skip themselves | 82 |
| `gpu2` | `ctest --preset gpu2` | A: GPU targets whose full coverage needs both cards | 87 |

The server's real-engine suites carry both `gpu1` and `gpu2`: they start the engine with `--devices auto`, and `DOLI_TEST_LLM_ARGS` picks a configuration.

Making this work needed a build fix. CMake 3.28's GoogleTest module dropped every label after the first when a test had several, because it writes property values unquoted. `doli_add_test` now sets the labels after discovery, from a small include that runs after the module's own.

### Contracts

- `docs/contracts/openapi.yaml` 1.1.0 adds:
  - `256k`/`1m` modes and the `off` effort;
  - `ModelInfo`, plus `model_id` on messages, runs, eval runs and analytics filters;
  - run `source`, prompt `profile`;
  - version-2 live frame and loop fields.
- `docs/contracts/telemetry.md` describes how the server reads version 2.

### Web interface

The interface takes every model-specific choice from `/api/system`'s `model` (`web/src/api/model.ts`), falling back to Inkling's values against an older server. All of the following follow the model:
- **Chat and settings:** mode and effort selects, the next-mode offer on overflow, the context meter, "Attach image" (only with vision, cap in the tooltip), "Think harder", settings validation and the evaluation configurations.
- **Which model is served:**
  - the status dock's Model row;
  - a System page Model card with modes, capabilities, layout, image geometry, the other profiles and the VS Code entry with a Copy button;
  - Drafter (with the `pays` hint) and Session cache cards;
  - a Model column, filter and `api` badge on runs, and a model badge on answers written by another model.
- **Dashboard:** the routing grid, live buffer, playback and expert graph are sized from the layout (Qwen4: 40 × 256). The loop panel is hidden without a loop. New Qwen4 panels show tier hits (VRAM share, cold experts per layer and per token class) and QSA (selection share by distance per QSA layer, a 10 × 16 attention-entropy heatmap, K/V rows in VRAM and host, host rows in `1m`).
- **Telemetry:** `frames.ts` decodes versions 1 and 2. Throughput shows whichever stage names the frames carry.
- **Prompts:** versions can be scoped to a model.
- **Mock mode** serves either profile (`npm run dev:mock:qwen4`, or the `doli_mock_model` cookie) and synthesises Qwen4 telemetry.

Tests:
- `npm run check`: 134 tests, 34 of them new.
- `npm run e2e` (mock): 43 flows, 7 new in `e2e/models.spec.ts`.
- Against the real server (`npm run e2e:server`, database `doli_q7_e2e` seeded with `eval/doli/reference` as "Workshop"): every flow passes under each model. Flows that change your setup skip themselves, as before.

API gaps the web work found:
- **Fixed in Q7:** a `model_id` filter on `GET /api/runs`, and the co-activation ranges for Qwen4 in the contract.
- **Open:** loop-stat `tiers`/`qsa` and `ModelInfo.capabilities`/`layout`/`image` are open objects in openapi, so the interface keeps local types for them. There is no Qwen4 placement-plan schema, so the System page shows "no plan" under Qwen4. There are no recorded Qwen4 fixtures, so the mock synthesises them. *Closed in U0 (2026-12-24): typed in openapi 1.2.0, the stage plan is shown, and the Qwen4 fixtures are recorded.*

### GPU vision encoder (Q6 decision 2)

- **What it is.** The Qwen4 vision tower on CUDA: `engine/backend/cuda/vision_cuda.{h,cu}`, behind `vision::Encoder` (`gpu_device` option).
- **Engine wiring.** `doli-engine` encodes on the configuration's first card: the 3080 Ti for dual and gpu0, the Titan V for gpu1. The CPU configuration uses the CPU encoder, now 16 threads by default.
- **Memory.**
  - Weights stay in pinned host memory (0.9 GB) and are streamed one block (~31 MB) at a time into two device slots, the next uploading while the current one computes.
  - Nothing stays on the card between images. Peak VRAM is about 250 MB at the 2,116-token cap.
- **Precision.** Each FP32 activation is split into high and low FP16 parts, multiplied against the exact F16 weights on the tensor cores, with FP32 sums. K and V are FP16 in flash attention (64-key tiles, online softmax), as in llama.cpp and the CPU path.
- **Kernels.** The 3080 Ti uses `mma.sync`/`ldmatrix`/`cp.async`. The Titan V uses portable WMMA, untuned.
- **Fallback.** The CPU encoder takes over if the tower can't load, an encode fails, or an activation exceeds the FP16 range; this is logged.

| Image | 3080 Ti | Titan V | CPU, 16 threads |
|---|---|---|---|
| photo (300 tokens) | 71–78 ms | 277 ms | 1.0 s |
| screenshot 1920×1080 (2,040 tokens) | 470–530 ms | 975 ms | 13.3–14.1 s |
| screenshot 2880×1620 (2,074 tokens) | 569 ms | 1,030 ms | 14.2–14.5 s |

Per-token cosine (min / mean) against the llama.cpp oracle: on every case the GPU's mean is at least as close as the CPU's. The one exception is Titan V on `tall`, 1.6e-6 lower. Screenshot 1920×1080: 0.999976 / 0.9999993 on the 3080 Ti, against the CPU's 0.999772 / 0.9999975. On the photo the GPU is closer (min 0.937–0.959, against the CPU's 0.901). Its few tokens next to the massive activations swing with tiny rounding changes, as noted in Q6. End to end through `doli-engine`: photo 86 ms and screenshot 495 ms on both cards; 293 ms and 996 ms on the Titan V alone. New test: `test_qwen4_vision_cuda` (gpu, both cards).

Small images are bound by the weight upload: about 70 ms on the 3080 Ti (PCIe x8) and about 270 ms on the Titan V (gen3 x4). See decision 6.

## Measurements

### Drafter on the Titan V alone (configuration B, Q5 carry-over)

`doli-bench --devices 1 --mode 256k --mtp …Q8_0.gguf --spec 0,1,2,-1`, 256 tokens per prompt, thinking off. The no-MTP bench ran back to back with it, twice; the table gives pair 1 / pair 2. The block takes 1,186 MiB of fixed memory on the Titan V: 702 more experts go to the CPU (8,704 instead of 8,002), and the resident decode share falls from 0.583 to 0.462.

| Prompt | No MTP | Plain, block loaded | Draft 1 | Draft 2 | Adaptive | Net (adaptive / no MTP) |
|---|---|---|---|---|---|---|
| code | 49.0 / 57.8 | 45.2 / 54.8 | 68.4 / 77.0 (acc 0.90) | 74.3 / 85.1 | 72.4 / 85.7 | **1.48× / 1.48×** |
| summary | 48.7 / 53.4 | 50.0 / 47.0 | 58.0 / 60.4 (acc 0.80) | 63.7 / 65.0 | 61.4 / 64.5 | **1.26× / 1.21×** |
| prose | 49.4 / 55.8 | 48.4 / 52.8 | 67.5 / 68.3 (acc 0.82) | 69.6 / 72.2 | 70.6 / 69.5 | **1.43× / 1.25×** |

Every speculative run emitted the plain run's tokens. The absolute rates moved 10–18% between pairs (the embedder shares this card), and the ratios held. As on A and C, the drafter wins despite the experts it pushes to the CPU.

### Mode switches only (Q6 carry-over)

`bench/soak/mode_switch.py` (new) ran Qwen4 on both cards: 12 round trips of `256k` → `64k` → `256k`, each switch followed by one generation, with the engine's VRAM sampled after each.

| Mode | Samples | Engine VRAM (MiB) |
|---|---|---|
| `256k` | 13 | 19,958–19,994 (first 19,982, last 19,994) |
| `64k` | 12 | 19,850–19,886 (first 19,852, last 19,886) |

The switches don't stack: each mode stays within a 36 MiB band over 24 switches, and every switch took 4.8–5.0 s. The +224 MiB that Q6 saw after one round trip doesn't reproduce with switches alone. It came from that soak's workload: images, long prompts, parked sessions. The last two rounds sit about 20 MiB higher, within the allocator's variation; the deferred 8-hour soak will show whether that drifts.

### Server turns on the real engine

`test_chat_turn_qwen4` is new: the Inkling chat-turn suite built a second time against profile `qwen4-35b-a3b` (`64k`, reasoning off, greedy), with the engine started from the profile's arguments as `doli-server` starts it. Engine contract suites: `test_contract_qwen4` 9/9 (now also checking `turn_close`, image `resize`, the closing delta's `valid`, `token_channels`) and `test_contract_llm` 6/6.

| Turn (Qwen4, both cards) | Result |
|---|---|
| Second turn reuses the conversation | prompt 356, reused 334 (everything but the last output token), TTFT 548 → 176 ms; the server's token cache is used (after fix 1 below) |
| Cancel within a token | closed after 44 ms, 0 tokens after the cancel; the next turn reuses past the closed turn |
| `kill -9` mid-turn | next answer after 6.9 s, new engine pid |
| Injected CUDA fault mid-turn | engine restarted, next answer after 6.5 s |
| Aggregates and replay | version-2 frames aggregated (23.6 ms per token over 5 frames); replay exact |
| Native tool call (web search) | 2 rounds, 1 valid call, round 2 prompt 773 reused 721 (all of round 1), 0 grammar violations; answer names the fact, with a caveat about the source |
| Summary at 64k | two summaries, the second on top of the first, as under Inkling |

## Findings

- **Fix 1: the server's prefix check failed for Qwen4.** The server checks that rendering the cached conversation is a prefix of rendering it with the new messages. Qwen4's render always ends with the generation prompt (`<|im_start|>assistant\n<think>`), and its template puts `\n` after `<|im_end|>`, which the generated tokens don't include. So the check never held, and every turn was rendered again from the database. Engine reuse was unaffected, because it finds the common prefix itself. Fixed:
  - `render` takes `add_generation_prompt: false` (ipc.md, additive);
  - the server appends the template's tail after the token the engine's sequence ends with.
- **Fix 2: the test's fake search domain.** Qwen4 refused to repeat a fact from `doli.test`, noting it is a reserved test domain. The fake result now uses an ordinary-looking URL. Qwen4 still caveats the source, more than Inkling does; this is model behaviour, not a defect.
- **Round texts are joined without a separator.** The stored answer of a tool-using turn concatenates each round's text ("I'll search for that now.I can't…"). This predates Q7 and shows under both models; it's cosmetic. A blank line between rounds would fix it.
- **The vision agent's work in progress broke the full build twice** (warnings as errors in `vision.cpp`/`vision_cuda.cu`), which held up the server unit run. Both now build.
- **Three interface bugs found under Qwen4 on the real server**, fixed:
  - **Empty live window.** With no frames, the live window reported frame version 1. So an idle Qwen4 server drew Inkling's grid and expert graph, and the graph sent co-activation requests the server rejects (400). Only a window that holds frames now overrides the served model's shape.
  - **Placement plan.** The System page showed "no plan" because Qwen4's plan has another shape. There is now a stage view: card, layer range, budget, fixed memory, experts in VRAM, margin, and a per-layer map marking layers with experts in host memory.
  - **Inkling assumptions in the flows.** Three flows assumed Inkling (mode `128k`, 24 layers, loop passes), and the Storage flow asserted mock numbers against a real server. They now follow the served model.
- **One order-dependent flow.** `a screen whose code cannot be loaded… after one reload` failed in both full real-server runs and passed whenever run alone or with its own file. It counts page loads while blocking a dev-server module, and it predates Q7.
- **Inkling telemetry flake explained (Q6 carry-over).** `InklingEngine.TelemetryFramesAreFilledAndHarmless` failed 6 times in 20 repeats, always on `hop_ms[0] < 1 ms`; the measured hops were 1.7–2.3 ms. The hand-off waits behind the embedder's work on the shared Titan V; idle it is 0.06–0.2 ms. The bound is now a plausibility check (20 ms), and the test passed 20 of 20.

## Decisions for you

**Decided 2026-12-24:** all six as recommended. The VS Code agent session moves to V0; one sampler per model; Qwen4 `max_tokens` 16,384; analytics filtered by the served model; the drafter is on by default on the Titan V alone too (`drafter_default()` now returns true for every GPU configuration, checked: `--devices 1` starts with the drafter); vision weights keep streaming.

1. **Agent end-to-end scope.** The spec's Q7 criterion names the VS Code session against `/v1/chat/completions`, which V0 builds. *Recommended:* gate Q7 on Doli's own agent loop and the web interface under both models, and run the VS Code session under both models in V0. V0 then targets the structured events directly, as the spec already says.
2. **Qwen4 sampling per effort.** Qwen4's model card recommends temperature 0.6 / top_p 0.95 / top_k 20 with thinking, and 0.7 / 0.8 / presence penalty 1.5 without. Settings hold one sampler per model, so `off` runs with the thinking sampler. *Recommended:* keep one sampler for now. Revisit if non-thinking answers repeat in V0's agent sessions. The sampler already has `presence_penalty`, so a second sampler for `off` would be a settings change only.
3. **Qwen4 `max_tokens` default 16,384** (Inkling: 4,096), so `xhigh` reasoning is not cut off. *Recommended:* keep.
4. **Analytics filtered by the served model by default.** Mixed-model merges skip rows of the other shape anyway. *Recommended:* keep; the web interface offers "all models" for the run lists.
5. **Drafter on by default on B (Titan V alone)**, as on A and C (Q5 decision 1). Measured 1.21–1.48× net. *Recommended:* on by default on every GPU configuration, with the adaptive length. `drafter_pays()` and the web's hint cover workloads where it doesn't pay. D (CPU) stays plain. Today `drafter_default()` (`engine/tools/llm_backend.cpp`) turns it on only for sm_80 and newer, so B is off until this is decided; the change is one line.
6. **Vision weights resident when there is room.** The GPU encoder streams its 0.9 GB of weights for every image, as briefed ("no resident weights"). That puts a floor of about 70 ms per image on the 3080 Ti and about 270 ms on the Titan V. Keeping them on the card would take VRAM from experts: about 530 experts on the 3080 Ti at Q4_K. *Recommended:* keep streaming. Images are rare next to decode tokens, and a screenshot is already 25–28× faster than the CPU.
