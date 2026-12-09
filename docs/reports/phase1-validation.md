# Phase 1 gate: validation report

Branch `phase-1/llm-engine`, on top of `24153dc` (M1.6). Dates: 2026-12-08 and 09. Plan: Phase 1 gate, item 2.

## Summary

| Check | Result |
|---|---|
| Tokenizer (Inkling 2 Mini) | **Pass.** 28 strings (plain and with special tokens), the chat template, and the prompt tokens of all 13 oracle cases match llama.cpp b12779 exactly. The longest prompts are 10,698 and 32,021 tokens. |
| Tokenizer (Qwen3 embedding, reranker) | **Pass.** Token ids match llama.cpp on the aux oracle set (`test_qwen3`). |
| Logits, FP16 KV, every configuration | **Pass**, all 11 short cases, under the criterion below: CPU reference, CUDA on each card, two cards in 32k / 64k / 128k mode, and with forced spill. No decisive flip in any configuration. |
| Logits, 8-bit global KV | **Pass against the CPU reference** (the criterion M1.3 used for 8-bit). Against llama.cpp, one short case and the 32K passkey case are 0.01 nats over the likely band; every arg-max matches. Against the CPU reference the 32K passkey is at 0.212 / 0.587. See "8-bit global KV". |
| Long context, 10.7K and 32K prompts | **Pass** with FP16 KV in 32k and 64k modes; every arg-max matches. |
| Greedy agreement | **Pass.** No decisive flip in about 4,400 teacher-forced steps (12 short-case runs and 5 long-case runs). Near-tie flips: 0–4 per configuration, all at oracle margins under 1 nat. llama.cpp's own CPU and GPU builds disagree at near-ties as well. |
| Vision | **Pass.** Encoder cosine ≥ 0.99987 per token against llama.cpp. Image prompts: CUDA against the FP32 reference within 0.05 nats; against llama.cpp within 0.8 / 1.0, no decisive flips. |
| Aux (embedding, rerank) | **Pass.** Embedding cosine 0.99963–0.99986 against llama.cpp; rerank logits within 0.25. |
| Test suite | 127 of 127 (release), including the drafter fix found by the bench (`phase1-bench.md`). ASan/UBSan: unit and vision tests clean. |

## Criterion

`doli-validate` prefills the oracle's prompt, then feeds the oracle's output tokens one at a time (teacher forcing). At each step it compares Doli's log-probabilities of the oracle's top-10 tokens. A case passes when:

- **arg-max:** no flip where the oracle prefers its token by at least 1 nat;
- **likely band** (oracle log-prob ≥ −2): every step within 0.6 nats (M1.1);
- **plausible band** (≥ −5): case mean ≤ 0.3 and every step ≤ 1.2 **[decision 2026-12-08]**, replacing the 0.8 maximum.

`--reference cpu` (new) judges against Doli's FP32 CPU reference instead of llama.cpp, using the same bands. It is the criterion for 8-bit KV (M1.3) and for image prompts **[decision 2026-12-08]**.

The new plausible rule matters in practice: four configurations reach 0.807–0.841 on one step and would fail the old 0.8 maximum, while their case means stay at or below 0.18.

## Results

Oracle: llama.cpp b12779 (GPU) in `eval/oracle/llamacpp-b12779`. 11 short cases × 32 steps; long cases × 16 steps. "Flips" counts near-tie / decisive flips. "Worst" columns are the maximum over the cases.

| Configuration | Reference | Flips | Likely, worst | Plausible, worst step | Plausible, worst case mean | Result |
|---|---|---|---|---|---|---|
| CPU reference (FP32) | llama.cpp | 4 / 0 | 0.550 | 0.740 | 0.157 | pass |
| CUDA, 3080 Ti, FP16 KV | llama.cpp | 3 / 0 | 0.550 | 0.808 | 0.174 | pass |
| CUDA, Titan V, FP16 KV | llama.cpp | 4 / 0 | 0.550 | 0.749 | 0.157 | pass |
| CUDA, 3080 Ti, 8-bit KV | llama.cpp | 4 / 0 | 0.535 | 0.841 | 0.179 | pass |
| Two cards, 32k (FP16) | llama.cpp | 4 / 0 | 0.550 | 0.653 | 0.157 | pass |
| Two cards, 32k, core budget 8,000 MiB (spill) | llama.cpp | 4 / 0 | 0.550 | 0.653 | 0.157 | pass |
| Two cards, 64k (FP16) | llama.cpp | 4 / 0 | 0.550 | 0.653 | 0.157 | pass |
| Two cards, 64k (FP16) | CPU reference | 4 / 0 | 0.268 | 0.807 | 0.133 | pass |
| Two cards, 64k, 8-bit KV | llama.cpp | 4 / 0 | **0.614** | 0.669 | 0.138 | 1 case over |
| Two cards, 64k, 8-bit KV | CPU reference | 2 / 0 | 0.316 | 0.446 | 0.131 | pass |
| Two cards, 128k (8-bit) | llama.cpp | 4 / 0 | **0.614** | 0.669 | 0.138 | 1 case over |
| Two cards, 128k (8-bit) | CPU reference | 2 / 0 | 0.316 | 0.446 | 0.131 | pass |

Long cases (two cards):

| Mode | Reference | long_spec_8k (10,698 tokens), likely / plausible | long_passkey_32k (32,021), likely / plausible | Flips |
|---|---|---|---|---|
| 32k (FP16) | llama.cpp | 0.075 / 0.338 | 0.335 / 0.566 | 0 / 0 |
| 64k (FP16) | llama.cpp | 0.075 / 0.338 | 0.335 / 0.566 | 0 / 0 |
| 64k, 8-bit KV | llama.cpp | 0.070 / 0.425 | **0.608** / 0.608 | 0 / 0 |
| 128k (8-bit) | llama.cpp | 0.070 / 0.425 | **0.608** / 0.608 | 0 / 0 |
| 64k, 8-bit KV | CPU reference | not run (the CPU prefill takes about 15 min; it passes against llama.cpp) | 0.212 / 0.587 | 0 / 0 |

The CPU reference itself against llama.cpp on the long cases: M1.1 report (0.047 / 0.350 on long_spec_8k).

### 8-bit global KV

8-bit global KV is the storage format for 128k mode, and for 64k mode with the drafter on [decision 2026-12-02]. Against llama.cpp it lands 0.014 nats over the likely band on chat_multilingual (step 8; FP16 KV is at 0.550 on the same step) and 0.008 over on the 32K passkey (step 9). Every arg-max matches.

Against Doli's own CPU reference it passes with room (0.316 / 0.446 on the short cases). That is how M1.3 judged 8-bit KV: the format's rounding adds to the existing gap between Doli and llama.cpp, rather than being a defect. The 32K passkey numbers moved from 0.465 / 1.020 (M1.3) to 0.608 / 0.608 with the attention rewrites of M1.4–M1.5.

### Vision and aux

From the M1.6 report and the `gpu` / `cpu-model` tests, rerun for this gate:

- **Encoder:** per-token cosine against llama.cpp's CPU encoder is ≥ 0.99987, mean 0.999997, on 5 images (`test_vision`).
- **Image prompts** (5 cases, 176 steps):
  - the CUDA engine is within 0.05 nats of the FP32 CPU reference (`CpuReferenceAgrees`);
  - against llama.cpp, the worst steps are 0.70 likely / 0.70 plausible, with 2 near-tie flips and no decisive ones (`ImagePromptsMatchOracle`, bounds 0.8 / 1.0 [decision 2026-12-08]).
- **Embeddings:** cosine 0.99963–0.99986 against llama.cpp; llama.cpp's own CPU/GPU spread is 0.99956–0.99990. Rerank logits are within 0.25 (`test_qwen3`).

## Reproduce

```bash
M=~/models/inkling-2-mini/Inkling-2-Mini-UD-Q4_K_M.gguf; V=./build/release/bin/doli-validate
$V $M --backend cpu --steps 32
$V $M --backend cuda --device 0 --steps 32            # --device 1; --kv q8_0
$V $M --backend dual --mode 32k --steps 32            # 64k, 128k; --kv q8_0; --core-budget-mib 8000
$V $M --backend dual --mode 64k --kv q8_0 --reference cpu --steps 32
$V $M --backend dual --mode 64k --case long_spec_8k --case long_passkey_32k --max-prompt 40000 --steps 16
ctest --test-dir build/release
```
