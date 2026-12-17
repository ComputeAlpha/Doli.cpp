# H0 report: Inkling on one card and on the CPU

Branch `engine-build/qwen4`, 2026-12-17. Spec: `docs/qwen4_spec.md` 17 (hardware configurations), 6.3 (T3, CPU-executed experts). Nothing is committed; the changes are in the working tree for review.

Configurations (17.1): **A** both cards, **B** Titan V alone, **C** 3080 Ti alone, **D** CPU alone. B and C were run with the other card hidden (`CUDA_VISIBLE_DEVICES`), D with `--devices cpu`, as 17.6 asks.

## Exit criteria (17.6, Inkling)

| | A, both cards | B, Titan V | C, 3080 Ti | D, CPU |
|---|---|---|---|---|
| **Numerical** (`doli-validate`, 13 cases with logits, the 8K and 32K prompts included) | 13/13 pass | **12/13.** `chat_multilingual` is 0.609 over the 0.6 likely band at its known near-tie step (decision 1) | 13/13 pass | 13/13 pass |
| **Function**: `EngineTurn` (prefix reuse, cancel within a token, `kill -9` and CUDA-fault recovery, frames and replay, native tool call, summary) | 7/7 | 7/7 | 7/7 | 7/7 (generation waits ×8) |
| **Function**: vision (`rainbow.ppm`, greedy) | existing `VisionCuda` tests | same answer as C and D | same answer | same answer |
| **Function**: 32K passkey (the default mode's) | pass | pass, logits within bands | pass | pass, prefill 582 s |
| **Function**: VS Code agent session | V0 | V0 | V0 | V0 |
| **Speed**: decode empty / at fill | 70.5 / 57.5 at 60K | 37.1 / 34.5 at 32K | 46.9 / 43.0 at 32K | 13.8 / 9.8 at 32K |
| **Speed**: prefill | 2,066 tok/s (4,096) | 534 tok/s (4,096) | 651 tok/s (4,096) | 148 tok/s (512) |
| **Floor**: best tuned llama.cpp, same file (pp512 / tg64) | — | 159 / 24.8: **met** (3.4× / 1.5×) | 181 / 33.0: **met** (3.6× / 1.4×) | 73.3 / 12.8: **met** (2.0× / 1.08×) |
| **Placement**: expert evaluations served from host RAM | 0 (no spill at 64K) | 22.9% (11 of 24 layers' experts in host RAM, 6,986 MiB) | 20.8% (10 layers, 6,440 MiB) | 100% |

All speed rows are appended to `bench/history.csv`, which now has a `config` column. Older rows are marked `dual`; single cards are named, because device indices change when other cards are hidden. Section 17.5's estimates were 15–25 tok/s on one card and 6–12 tok/s on the CPU; the measurements are above both.

The share served from host RAM is low because the planner keeps the looped core layers, visited three times per token, in VRAM. It moves the prefix and suffix experts (layers 0–4 and 18–23) to host RAM first. Every layer's experts sit wholly on one side, so the share follows from the plan; the frames' expert ids give the same count.

**No regression on A.** Back to back against the pre-H0 build (1ec80b3, built from `git archive`), alternating, two rounds each:

| fill | pre-H0, tok/s | H0, tok/s |
|---|---|---|
| 0 | 72.0, 75.4 | 76.6, 75.1 |
| 32,768 | 64.7, 65.8 | 65.8, 64.8 |
| 60,000 | 59.2, 61.3 | 59.8, 61.3 |
| prefill 4,096 | 2,235, 2,241 | 2,249, 2,268 |

The single A run appended to history (70.5 / 57.5) came later, when the cards were busier. The alternating pairs are the comparison to trust.

## What was built

| Area | Files | Notes |
|---|---|---|
| Interfaces | `graph/session.h`, `graph/decode_session.h`, `mtp/drafter.h` | `Session` moved up a level; `DecodeSession` is what the generator and the speculator drive (step, verify, commit, features, frames). `Drafter` is abstract, with `CudaDrafter` as its implementation. The runtime and the speculator now build without CUDA |
| Pinned thread pool | `backend/cpu/thread_pool.{h,cpp}` | One worker per physical core (`core_cpus()` from the sysfs topology), pinned. Workers spin briefly before blocking. `pin_caller()` pins a host callback |
| Quantised mat-vec / GEMM | `backend/cpu/qmatmul.{h,cpp}` | AVX-512 VNNI on Q8_0, NVFP4 and Q5_K in their file layouts. Activations are Q8_0 per 32 values; output rows are split across threads, so results are deterministic |
| CPU experts | `graph/inkling2_loop/cpu_moe.{h,cpp}` | Groups routing slots by expert, then runs gate-up, SITU and down; the per-token combine keeps slot order. This one code path serves both T3 and the CPU session |
| Fast CPU session | `graph/inkling2_loop/fast_cpu_session.{h,cpp}` | FP16 K/V caches. Attention splits keys into fixed ranges and combines them in order; the loop's mixing and control steps run here too. Frames carry Tier A and Tier B, with host times per stage. Tested against the CPU reference and the oracle (`test_inkling_fast_cpu`, 5 tests) |
| T3 on one card | `cuda_session.{h,cpp}` | A host node inside the CUDA graph: the MoE input and routing are copied to pinned memory, the CPU runs the experts, and the sum is copied back. With `t3_only()` there is no device staging buffer |
| Configuration at start-up | `graph/inkling2_loop/runtime.{h,cpp}` | `Runtime` resolves `--devices auto/cpu/N/N,M` to dual, gpuN or cpu. It sizes one card's placement (experts that do not fit go to pinned RAM), builds the matching session and reports the plan as JSON |
| Engine | `tools/doli_engine.cpp` | The LLM role runs on `Runtime` and builds without CUDA (then it serves on the CPU). `hello`/`status` report `configuration` and `devices`. The drafter runs only in A |
| Tools | `doli-bench --devices --threads --t3-max`, `doli-validate --backend fastcpu`, `--t3`, `doli-info --model` | `doli-info` prints the RAM the CPU configuration needs per mode (17.7 / 18.7 / 20.7 GiB at 32K / 64K / 128K) |
| CPU baseline | `backend/cpu/cpu_features.{h,cpp}` | AVX512-BF16 and VBMI are now required, and `missing()` names what a CPU lacks. The CPU and one-card configurations refuse to start without them |

## Findings

**T3 beats streaming at every chunk size, so there is no per-layer calibration.** The plan assumed a calibration step that would pick T3 or PCIe streaming (T2) for each layer. Measured per 256-token chunk:

| | T2, streams all host experts | T3, CPU runs them |
|---|---|---|
| 3080 Ti (7.9 GB host experts, ~11 GB/s) | ~0.7–0.8 s | 0.44 s |
| Titan V (8.5 GB, ~2.8 GB/s on its Gen 3 x4 link) | 3.1 s | 0.56 s |

The T2 cost is the same for every layer (it is link bandwidth), so the choice does not vary by layer. The one-card default is now T3 for every chunk, so the session needs no expert staging buffer. That freed a layer's worth of VRAM per card for experts, and Titan V decode went from 34 to 37 tok/s. Prefill went from 318 to 651 tok/s on the 3080 Ti and from 80 to 534 tok/s on the Titan V. T2 remains for A's spill and behind `Runtime::Options::t3_max_tokens`, for a future card with a fast link and large prefill chunks.

**Bug found and fixed: replayed graphs ran T3 with the wrong length.** A captured graph's host node kept a pointer to a call record that every T3 launch shared. After a short chunk (4 tokens, for example the new part of a prompt after prefix reuse), every replayed decode step ran 4 rows of experts on the CPU: 21 → 38 ms per token. The output stayed correct, because only row 0 was copied back. Each chunk length now has its own call records.

**CPU decode was paying for scalar tanh.** The loop's control step evaluates about 400K tanh per token. A vector tanh built on `v_expf` cut 80.7 → 72.4 ms per token. In the CPU's frames, passes 2 and 3 now take 17.3 ms against pass 1's 15.0. The remaining gap is the control step's small matrix dispatches; batching the three attention-side controls into one dispatch is the next step if more is wanted.

**The CPU frames mean the same as the GPU's.** Compared on the same greedy turn against C: tokens are identical and 98% of the chosen experts match (the rest are near-ties in the last slot). Router entropy differs by 0.005 on average; the largest difference, 0.22, is at a deep visit where the experts already differ. Residual norms and loop deltas agree within 2–4%, and attention entropy within 0.13 nats.

**llama.cpp on one card** fits only with op offload off (`-nopo 1`). With it on, llama.cpp copies CPU-resident experts to the card for large batches and runs out of memory at every split tried. Its best results came at 12 CPU-MoE layers with a 256-token ubatch. Raw tables are in the scratch logs and quoted above.

## Decisions for you

1. **Titan V and `chat_multilingual`.** The worst likely deviation is 0.609 (0.634 at a longer context), against the 0.6 band. It occurs at step 8, the case's known near-tie flip (reference lead under 1 nat). Every backend sits at 0.55–0.63 on that step: T2 on the same card 0.550, the CPU session 0.574, A passes. Every other step of the case is ≤ 0.29, and the 3080 Ti with the same code gives 0.208. Options:
   - (a) Exclude near-tie steps from the likely band, as the M1.1 gate does for flips.
   - (b) Keep the gate and look at precision in the CPU expert path (the down projection quantises the SITU output to Q8_0, as llama.cpp's MMQ does).
   - (c) Accept B at 12/13 for now.

   I recommend (a): the deviation is the tie itself, not a T3 error.
2. **Default modes:** A `64k` as before, one card `32k`, CPU `32k`. Each byte of cache on one card displaces experts, and the CPU pays global attention in full: decode drops from 13.8 to 9.8 tok/s at 32K. Confirm, or pick `64k` for one card.
3. **Drafter:** on in A only. On one card it would cost about 1.2 GiB of experts (17.4); the CPU session has no verify path. Confirm.
4. **Test labels (17.6 asks for `cpu`, `gpu1`, `gpu2`).** Current labels are `unit`, `cpu-model`, `gpu`, `db` (doli_plan.md test tiers). Proposal:
   - Keep `cpu-model`.
   - Add `gpu1` to tests that need one card: `test_cuda_*`, `test_vision_cuda`, and `EngineTurn` with `DOLI_TEST_LLM_ARGS="--devices N"`.
   - Add `gpu2` to the dual tests.
   - Run the CPU turn tests via `DOLI_TEST_LLM_ARGS="--devices cpu"`.

   `test_inkling_cuda` mixes single-card and dual tests and would be split. I have not relabelled anything.
5. **17.3, the Titan V's slot.** With T3 the link no longer limits Inkling's prefill (534 tok/s on x4). Moving the card matters less for Inkling than the spec assumed; re-check for Qwen4, whose prefill streams more.

## Not done here

- The VS Code agent session test belongs to V0.
- Server and frontend: `hello` now reports `configuration` and `devices`, and the server can already pass `--devices` through `engines.llm.args`. Two changes are needed in Q7:
  - The settings always send `--mode` (default `64k`), which overrides each configuration's default; it should become `auto`.
  - The web and VS Code entries should read the context window and drafter availability from `hello`.
- `EngineTurn` gained `DOLI_TEST_LLM_ARGS`, which passes extra engine arguments and scales the generation waits when it sees `cpu`.
- The CPU long prompts (8K, 32K) were validated before the tanh change; the 13 short cases were re-run after it and pass.
- The Qwen4 rows of 17.6 come with the Q series.
