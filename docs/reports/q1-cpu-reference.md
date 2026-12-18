# Q1 report: Qwen4 CPU reference

Branch `engine-build/qwen4`, 2026-12-17. Spec: `docs/qwen4_spec.md` 14 (Q1 row), 3, 6.5, 9.2; main spec 5.9. Nothing is committed; the changes are in the working tree for review.

## Exit criteria

| Criterion | Result |
|---|---|
| Tokenizer `qwen4` | Matches llama.cpp b13415 on all 37 strings of the new Qwen4 tokenizer set (plain and with special tokens) and on the prompt tokens of all 16 captured cases |
| Chat render | Byte-identical to llama.cpp's `/apply-template` on all 14 chat cases whose text is inline (the 2 long cases load a file; their tokens match) |
| Full `qwen4` graph on AVX-512, FP16 K/V | Built: hyper-connections, GDN, QSA with the block indexer, the n-gram (PLE) path, MoE with the shared expert, the final mixer. **Every block reproduces llama.cpp's own tensors** once both sides round activations the same way (below) |
| Logits within main 5.9 on the prompt set | Not attainable against llama.cpp for this model: llama.cpp's own CPU and GPU runs miss it against each other (likely band 1.56 nats, plausible 3.37, two decisive flips). Doli's distance to the oracle is the same as the oracle's distance to itself. **Replaced by the layer-by-layer check (decision 1): passes**, worst layer median 1.06% against a 2% limit (`chat_tool_call`, `chat_hello`, `agent_read_edit`) |

## What was built

| Area | Files | Notes |
|---|---|---|
| Model | `engine/graph/qwen4/model.{h,cpp}` | `qwen4exp` hyperparameters and weights, validated at load (layer pattern, `ssm_a < 0`, n-gram hash ranges, one PLE layer on a GDN layer, shared indexer pooling) |
| CPU session | `engine/graph/qwen4/cpu_session.{h,cpp}` | `qwen4::CpuSession : graph::Session`. f32 activations, weights dequantised per row, FP16 K/V and indexer keys, double-precision norms. Prefill in ubatches; logits for the last row only unless asked. A trace hook names each stage as llama.cpp's graph does |
| IQ4_NL | `engine/backend/cpu/quant.{h,cpp}` | The n-gram table's type: dequantisation and `can_dequantize` |
| Binder | `engine/graph/binder.h` | Inkling's GGUF binder lifted to `graph::BasicBinder<Error>`; Inkling keeps its alias |
| Tokenizer | `engine/tokenizer/tokenizer.{h,cpp}` | `PreSplit::kQwen35` for `qwen35` and `qwen4`: Qwen2's splitter with combining marks inside letter runs |
| Chat | `engine/tokenizer/qwen4_chat.{h,cpp}` | The Jinja template written out in C++: efforts, `enable_thinking`, reasoning kept in history, Qwen3-Coder XML tool calls, tool results reordered by call id, the template's own error messages. Text and token renderings as for Inkling |
| Validation | `engine/tools/doli_validate.cpp` | Dispatches on `general.architecture`. For `qwen4exp`: CPU backend, Qwen4 render check, the b13415 oracle by default. The case loop and the JSON writer are shared by both models. Debug flags `--dump-dir`, `--dump-special`, `--dump-inject` and the `DOLI_QWEN4_GGML_ROUNDING` switch (below) |
| Oracle | `bench/oracle/run_llamacpp_qwen4.sh`, `bench/oracle/tensor_dump.cpp`; `eval/oracle/llamacpp-b13415-qwen4{,-cpu}/` | Captures of the 16 cases on both cards and on the CPU alone (`-dev none`). `tensor_dump` writes llama.cpp's intermediate tensors as raw f32 for comparison with `doli-validate --dump-dir` |
| Prompts | `eval/engine_prompts/qwen4/tokenizer.jsonl` | The shared tokenizer set with Qwen4's special tokens and combining-mark cases (decomposed accents, Devanagari, Thai, Vietnamese, Hebrew points, zalgo) |
| Tests | `engine/tests/test_qwen4.cpp` (unit), `test_qwen4_model.cpp` (cpu-model), `test_quant.cpp` | Chat render against every captured prompt; n-gram hash on hand-checked values and 64-bit wrap; IQ4_NL rows; tokenizer and prompt tokens against the oracle; chunking invariance; the oracle's first step on three short cases |

## Agreement with llama.cpp

### The cases

Doli against the two captures, teacher-forced on each capture's tokens. The oracle comparison in the last column only covers the steps until llama.cpp's CPU and GPU runs generate different tokens, so it covers fewer steps than Doli's columns.

| Case | Prompt | Steps | vs CPU capture: likely / plausible max (mean) / flips | vs GPU capture: same | llama.cpp CPU vs GPU: likely / plausible max |
|---|---|---|---|---|---|
| agent_read_edit | 480 | 64 | 0.86 / 1.90 (0.26) / 0d 0n | 1.03 / 1.14 (0.16) / 0d 0n | 0.89 / 2.39 (first 161 steps) |
| agent_run_tests | 389 | 64 | 0.29 / 1.23 (0.15) / 0d 0n | 1.09 / 1.28 (0.18) / 1d 2n | 1.29 / 1.29 (first 1 step) |
| chat_arithmetic | 38 | 16 | 0.17 / 1.38 (0.12) / 0d 0n | 0.16 / 2.25 (0.23) / 0d 0n | 0.33 / 0.93 (first 16 steps) |
| chat_code | 44 | 64 | 1.19 / 1.19 (0.26) / 0d 6n | 1.38 / 1.78 (0.28) / 1d 4n | 0.35 / 0.44 (first 25 steps) |
| chat_code_long | 48 | 64 | 0.48 / 1.04 (0.11) / 0d 1n | 0.22 / 0.71 (0.07) / 0d 1n | 0.63 / 2.10 (first 87 steps) |
| chat_effort_xhigh | 37 | 64 | 0.46 / 0.78 (0.09) / 0d 3n | 0.44 / 0.82 (0.08) / 0d 1n | 0.33 / 0.82 (first 19 steps) |
| chat_hello | 33 | 33 | 3.33 / 3.33 (0.60) / 0d 1n | 2.70 / 3.62 (0.72) / 0d 1n | 1.56 / 3.37 (first 27 steps) |
| chat_multilingual | 38 | 63 | 1.02 / 2.02 (0.17) / 0d 2n | 1.64 / 1.70 (0.16) / 0d 1n | 1.50 / 1.50 (first 36 steps) |
| chat_multiturn | 66 | 64 | 0.89 / 1.63 (0.38) / 0d 3n | 2.47 / 2.47 (0.52) / 0d 7n | 0.24 / 1.12 (first 3 steps) |
| chat_reasoning_high | 46 | 64 | 0.72 / 0.90 (0.17) / 0d 0n | 0.42 / 1.16 (0.15) / 0d 0n | 0.54 / 0.97 (first 101 steps) |
| chat_system_persona | 56 | 64 | 0.80 / 2.89 (0.46) / 0d 2n | 0.84 / 2.06 (0.48) / 0d 2n | 1.01 / 1.28 (first 36 steps) |
| chat_tool_call | 211 | 31 | 3.33 / 4.29 (0.25) / 0d 0n | 3.24 / 5.15 (0.27) / 0d 0n | 0.64 / 1.46 (first 31 steps) |
| chat_tool_result | 304 | 17 | 0.98 / 1.51 (0.17) / 0d 0n | 0.78 / 4.02 (0.31) / 0d 0n | 0.76 / 2.69 (first 17 steps) |
| raw_completion | 7 | 32 | 0.31 / 1.84 (0.32) / 0d 1n | 0.91 / 0.91 (0.25) / 0d 1n | 0.15 / 0.63 (first 8 steps) |
| long_spec_8k | 14,854 | 64 | 1.03 / 2.39 (0.35) / 0d 2n | 0.61 / 1.24 (0.20) / 0d 0n | 0.74 / 0.74 (first 26 steps) |
| long_passkey_32k | 44,470 | 6 | 0.001 / 0.001 (0.00) / 0d 0n | 0.000 / 0.000 (0.00) / 0d 0n | 0.001 / 0.001 (first 6 steps) |

`d` = decisive flips (the oracle led by ≥ 1 nat), `n` = near-tie flips.

### Like for like

Pooled over the 411 steps where llama.cpp's CPU and GPU runs agree, so every pair is teacher-forced on the same tokens. "ggml-rounded" is Doli with activations rounded as llama.cpp's CPU backend rounds them (below).

| Pair | Steps | Likely mean | p90 | max | Steps > 0.6 | Plausible mean | p90 | max | Steps > 1.2 | Decisive flips | Near-tie flips |
|---|---|---|---|---|---|---|---|---|---|---|---|
| **llama.cpp CPU vs GPU** | 411 | 0.063 | 0.169 | 1.56 | 11 | 0.204 | 0.691 | 3.37 | 12 | 2 | 6 |
| Doli vs GPU capture | 411 | 0.079 | 0.169 | 3.24 | 14 | 0.227 | 0.660 | 5.15 | 17 | 1 | 5 |
| Doli vs CPU capture | 411 | 0.065 | 0.154 | 3.33 | 8 | 0.224 | 0.718 | 4.29 | 14 | 0 | 9 |
| Doli ggml-rounded vs GPU capture | 411 | 0.064 | 0.189 | 3.36 | 6 | 0.214 | 0.588 | 6.22 | 13 | 1 | 7 |
| Doli ggml-rounded vs CPU capture | 411 | 0.057 | 0.142 | 2.98 | 8 | 0.206 | 0.613 | 4.76 | 13 | 0 | 6 |

Means and 90th percentiles are those of llama.cpp against itself. The maxima are single steps, and llama.cpp's own configurations spread as far at those steps: at `chat_tool_call` step 0 (the worst), the token `Quick` has log-prob −1.26 in the CPU capture, −4.17 when the same CPU run offloads its big matmuls to a GPU, and −4.6 in Doli.

### Why the logits differ: llama.cpp's activation rounding, amplified

1. **llama.cpp's CPU backend quantises activations.** Before a Q8_0 or IQ4_NL matmul it rounds the input to Q8_0 (blocks of 32, F16 scale); before a K-quant matmul to Q8_K; before a BF16 matmul to BF16; flash attention takes an F16 query. Doli's reference keeps f32. On layer 0's mixer (13 tokens), a float64 NumPy computation gives exactly Doli's value (sum −479.086), and the same computation with Q8_0-rounded activations gives exactly llama.cpp's (−481.431, relative error 0.0000).
2. **With the same rounding, every block matches llama.cpp's tensors.** `CpuSession::Options::ggml_rounding` (the `DOLI_QWEN4_GGML_ROUNDING` switch, debug only) rounds as above. On layer 0 the mixer then matches to 0.0000, the GDN output to 0.0004, and the MoE output is **identical** on every token whose input is identical. The GDN output equals a float64 NumPy GDN to 0.00000 (exact) and 0.00004 (rounded), and the head mixer and LM head match llama.cpp's to 5·10⁻⁸ and 1·10⁻⁷.
3. **Layer by layer on llama.cpp's own input.** With `--dump-inject`, each Doli layer reads llama.cpp's residual from the layer below (211-token `chat_tool_call` prompt, rounded mode, pure CPU). The update each layer adds differs from llama.cpp's by a median of 0.0–1.0% (layers 5, 6, 8, 22 and 32: exact on most tokens). No layer kind (GDN, QSA, the n-gram layer 1) stands out. The occasional 10–30% on one token is a routing flip: the 8th and 9th experts' router logits differ by under 0.007.
4. **The model amplifies it.** Free-running, those per-layer differences compound: 0.3% after layer 0, about 16% in the residual at layer 38. Top-8-of-256 routing turns small input changes into different experts, and each flip is a large step. llama.cpp's CPU and GPU kernels round differently (Q8_0/Q8_K against Q8_1), so its two captures drift apart in the same way.

Doli's reference stays at f32, the precise side. Nothing found so far is a semantic difference from llama.cpp.

### A trap in llama.cpp "CPU" runs

With a CUDA device present, llama.cpp runs matmuls on the GPU for batches of 32 tokens or more, even when every weight is in host memory and `n_gpu_layers` is 0 (`op_offload`). A "CPU" tool run on this machine is then partly GPU arithmetic. On `chat_tool_call` the `</think>` token came out at −0.03 that way, against −0.56 in the `-dev none` server. `tensor_dump --ngl 0` now passes no devices, as `-dev none` does. Q0's `expert_usage` loads every backend the same way, so its prefill routing counts came partly from GPU arithmetic; that moves counts within noise and does not change Q0's findings.

## Long cases

Both long cases run past 2,048 tokens, so they exercise the indexer's top-k block selection (512 of up to 11,117 visible blocks at 44K).

- `long_passkey_32k` (44,470 tokens): retrieves the passkey `48213`, every step within 0.001 nats of both captures. Prefill took 436 s on the CPU reference.
- `long_spec_8k` (14,854 tokens): no decisive flips; against the GPU capture just over the bands (0.61 / 1.24), against the CPU capture 1.03 / 2.39, the same range as the short cases. Prefill took 137 s.

## Speed (a reference, not a target)

16 threads on the Ryzen 9 9950X (AVX-512), one prefill ubatch of up to 512: about 120 tokens/s prefill on short prompts and 14 tokens/s decode (0.07 s/token). Q2 and H1 are the performance milestones; `doli-bench` does not run Qwen4 yet, so there is no `bench/history.csv` row.

## Tests

- `test_qwen4` (unit): render against all captured prompts; option and error handling; n-gram rows on hand-checked parameters and the 64-bit wrap.
- `test_qwen4_model` (cpu-model): hyperparameters, tokenizer strings and prompt tokens against the oracle, chunking invariance (one prefill, chunks of 3 that split indexer blocks, token by token: same logits), first step of three short cases against the CPU capture.
- `test_quant`: IQ4_NL rows.
- All pass: `test_qwen4` 5/5, `test_qwen4_model` 5/5, `test_quant` 10/10.
- Regression after the binder lift and the tokenizer change: all 186 `unit` tests and all 40 `cpu-model` tests pass (Inkling included). GPU tests were not run; Q1 does not touch the CUDA path.

## Decisions for you

Decided 2026-12-17: 1 (layer-by-layer check, as recommended), 2 (CPU capture is the default), 3 (debug paths kept), 4 (noted). Spec 14 and 13 are updated; `bench/oracle/layer_check.sh` runs the check.

1. **The numerical criterion for Qwen4.** **[decision 2026-12-17]** The layer-by-layer check, median per-layer error ≤ 2%. The main 5.9 bands (0.6 likely, 1.2 plausible) were set at "about twice llama.cpp's own CPU-vs-GPU spread" for Inkling (M1.1). For Qwen4 that spread is 1.56 likely and 3.37 plausible, with two decisive flips. No implementation that rounds differently from llama.cpp's CPU path can meet the bands per case. Options:
   - **(a) Recommended.** For Qwen4 against llama.cpp, judge the distribution, not the worst step. Over the steps where llama.cpp's CPU and GPU runs agree, Doli against either capture must not exceed llama.cpp against itself: likely-band mean and p90, plausible-band mean and p90, and no more decisive flips (today: 0.065/0.154 against 0.063/0.169; 0.224/0.718 against 0.204/0.691; 0–1 flips against 2). Add the tensor-level check above (rounded mode, layer injection, median per-layer error ≤ 2%) as the semantic test; it is what catches a real bug. Per-case maxima stay in the report.
   - (b) Keep 5.9's rule and rescale it: twice llama.cpp's spread gives about 3 nats likely and 6.7 plausible. That passes today but would hide a real bug of a few nats.
   - (c) Keep the bands and judge against Doli's own rounded mode. Rejected: that would hold the reference to llama.cpp's rounding instead of the precise result.
   - Consequence for Q2: CUDA kernels are held to this CPU reference (spec 14). Their tolerance there depends on the kernels' activation precision; it is measured at Q2 with the same rounding switch, not guessed here.
2. **Which capture is the default oracle.** **[decision 2026-12-17]** The CPU capture; `doli-validate` now defaults to it. (It used the GPU capture `llamacpp-b13415-qwen4`, as for Inkling.) The CPU capture (`-dev none`) is closer in arithmetic to Doli's CPU reference (likely mean 0.065 against 0.079, no decisive flips). Recommended: keep both, and make the CPU capture the default for the CPU reference.
3. **Keep the debug paths?** **[decision 2026-12-17]** Kept. `ggml_rounding`, the writable trace hook, `doli-validate --dump-dir/--dump-special/--dump-inject` and `bench/oracle/tensor_dump.cpp` found every question in this milestone in minutes. Recommended: keep them for Q2's kernel work; they cost nothing when off.
4. **Chat module location.** The Qwen4 renderer sits beside Inkling's in `engine/tokenizer/` until Q6 builds the engine chat module (9.2) on both; no change now. For information.
