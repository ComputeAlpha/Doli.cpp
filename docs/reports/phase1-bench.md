# Phase 1 gate: bench report

Branch `phase-1/llm-engine`, on top of `24153dc`. Date: 2026-12-09. Tests: 127 of 127 pass (release). Plan: Phase 1 gate, item 3. Model: Inkling 2 Mini UD-Q4_K_M. Cards: RTX 3080 Ti (core, layers 6–17) and Titan V (edge: layers 0–5 and 18–23, LM head, drafter).

The GPUs are shared: the 3080 Ti drives the desktop and another process holds 1.4 GB on the Titan V. Speed claims below were measured back to back against the M1.5 commit (`34abbb9`), built from source in the same session.

## Summary

| Metric | Result | Target |
|---|---|---|
| Decode, 64K context | **60.1 tok/s** at 65,000 tokens; 76.3 empty | Floor 33.5 (best llama.cpp) — **met**. Stretch 60 at 64K — **met**, just. |
| Empty-to-32K slowdown | **1.95 ms** per token (13.10 → 15.05 ms) | ≤ 2.5 ms [decision 2026-12-08] — **met** |
| Prefill | 2,306 tok/s at 8K, 2,099 at 32K, 1,781 at 65K | — (llama.cpp: 544 / 303 / 193) |
| TTFT, cold | 3.6 s at 8K, 15.6 s at 32K, 36.5 s at 65K | warm prefix: only new tokens — **met** (IPC prefix reuse, M1.6) |
| Telemetry overhead (Tier A + B) | +0.52% and +0.48% at 65K | ≤ 1% — **met** |
| MTP speed-up | 1.04× in 32k mode (13 cases, outputs identical); 1.006× in 64k mode | — (M1.4: 1.05× / 1.07×) |
| Aux latency | query embedding 19.3 ms; rerank of 30 candidates 8.32 s | reported |
| VRAM | no spill in any mode; plan margins below | 64K with zero spill — **met** |
| Soak | 1 hour over IPC, both engines: 2,521 generations and 2,110 aux jobs, no failure; anonymous memory, fds and VRAM flat | 1 hour over IPC, no leak — **met** |

## Decode

`doli-bench`, 64k mode (FP16 global KV), both cards, 64 tokens per fill. Two rounds alternating the M1.5 and the current build; ms per token, mean of the rounds.

| Context | M1.5 build (`34abbb9`) | Current | tok/s (current) |
|---|---|---|---|
| empty | 13.22 | 13.10 | 76.3 |
| 8K | 14.50 | 13.80 | 72.5 |
| 32K | 15.77 | 15.05 | 66.4 |
| 65K | 16.50 | 16.65 | 60.1 |

Single runs differ by up to ±0.5 ms on this machine, so the two builds are equal: M1.6 changed nothing on the decode path. For scale, the M1.5 report measured 12.89 / 13.51 / 14.78 / 16.03 ms on a quieter desktop.

| Mode | Empty | Long context |
|---|---|---|
| 32k (FP16 KV) | 73.9 tok/s | 66.8 at 30K |
| 128k (8-bit KV) | 72.2 | 55.7 at 120K |

**Per-device time** (`--profile`, 64k mode; the per-layer events add about 0.8 ms):

| Context | Titan V: prefix + suffix + head | 3080 Ti: core passes 1 / 2 / 3 | Share (3080 Ti / Titan V) |
|---|---|---|---|
| empty | 1.90 + 1.98 + 1.05 = 4.93 ms | 2.65 / 3.38 / 3.56 = 9.59 ms | 66% / 34% |
| 32K | 2.22 + 2.29 + 1.05 = 5.56 ms | 3.11 / 3.63 / 3.53 = 10.27 ms | 65% / 35% |

Hand-offs per token: 18,432 bytes to the core and 36,864 back.

## Prefill and time to first token

64k mode, chunks of 1,024. TTFT is the prefill plus one decode step (about 13 ms).

| Prompt | Prefill | TTFT | llama.cpp b12779 (M1.5) |
|---|---|---|---|
| 8,192 | 2,306 tok/s | 3.6 s | 544 tok/s |
| 32,768 | 2,099 | 15.6 s | 303 |
| 65,000 | 1,781 | 36.5 s | 193 |
| 4,096 (32k mode) | 2,362 | 1.7 s | |
| 4,096 (128k mode) | 2,223 | 1.8 s | |

With a warm prefix, only the new tokens are prefilled (M1.6: a chat's second turn prefilled 12 of 115 tokens).

## Telemetry A/B

`doli-bench --telemetry-ab 32` at 65K: alternating pairs of 64 tokens with telemetry on and off.

| Run | On | Off | Overhead (mean / median pair) |
|---|---|---|---|
| 1 | 16.743 ms | 16.656 ms | +0.52% / +0.52% |
| 2 | 16.708 | 16.628 | +0.48% / +0.49% |

A first run with 16 pairs gave +1.64% mean, +0.82% median: the desktop load on the 3080 Ti dominates short runs. M1.4 measured +0.19% at 65K.

## MTP (drafter)

`doli-spec`, 256 greedy tokens per case, plain and speculative runs interleaved per case; every speculative output equals the plain one.

| Mode | Overall | Best cases | Worst cases |
|---|---|---|---|
| 32k (FP16 KV) | **1.041×** | chat_hello 1.14×, tool_result 1.14×, tool_call 1.12× | system_persona 0.95×, multilingual 0.95× |
| 64k (drafter forces 8-bit KV) | 1.006× | | |

The gain shrank since M1.4 (1.05× / 1.07×): plain decode got about 25% faster in M1.5 (62.5 → 78 tok/s on short prompts), verify rounds less (22–34 ms → 18–30 ms). The drafter stays off by default in 64k mode [decision 2026-12-08]; in 32k mode it pays off on tool calls and long prompts (1.08× on the 10.7K and 32K cases).

**Bug fixed during this gate:** with the drafter on, a prompt longer than 256 tokens aborted (`inject: more rows than ubatch`). Since M1.5 the engine prefills in chunks of 1,024 rows, and the drafter's scratch holds 256. That affected `doli-engine` in its default 32k mode as well as `doli-spec` and `doli-run`. Earlier tests only used shorter prompts. The drafter now injects in pieces (`cuda_drafter.cpp`). New GPU test `Spec.InjectionLargerThanDrafterUbatch`: pieces of 8 give the same tokens and acceptance as a whole injection.

## Aux engine (CPU, 6 threads)

`doli-aux-bench`, on an idle machine:

| | Doli | llama.cpp CPU (M1.6) |
|---|---|---|
| Query embedding | 19.3 ms | 41 ms |
| Ingest, 32 chunks of 512 tokens | 7.42 s (2,213 tok/s) | 19.5 s |
| Rerank, 30 candidates | 8.32 s (2,130 tok/s) | 23.2 s |

## VRAM

Planner output per mode (MiB), after the planner's 400 MiB per-card reserve; no tier-2 spill in any mode.

| Mode | 3080 Ti: weights + KV + scratch = total, margin | Titan V: weights + head + KV + scratch = total, margin |
|---|---|---|
| 32k | 7,013 + 1,010 + 577 = 8,602, **1,703** | 7,877 + 467 + 336 + 577 = 9,258, **656** |
| 64k | 7,013 + 1,778 + 577 = 9,370, **889** | 7,877 + 467 + 592 + 577 = 9,514, **400** |
| 128k | 7,013 + 1,874 + 577 = 9,466, **839** | 7,877 + 467 + 624 + 577 = 9,546, **368** |

The drafter adds 629 MiB on the Titan V in 32k mode (769 MiB in 64k mode, where it also switches global KV to 8-bit).

Measured during the soak (`nvidia-smi`, the whole card, so including the desktop's 0.8–1 GB on the 3080 Ti and the other process's 1.4 GB on the Titan V): peaks of 10,893 MiB on the 3080 Ti (32k mode with the drafter) and 11,288 MiB on the Titan V (64k mode) out of 12,288. The LLM engine's own peak over both cards is 19,586 MiB.

## Soak

`bench/soak/soak.py` (new) drove both engines over their sockets for 3,605 s, with the LLM engine recording every run (`--runs`, 2,521 records, 393 MB). Mix:

- **LLM:** 676 multi-turn chats (2–4 turns, token-level prefix reuse; 119 of them start with the 640×488 photo), 216 cancels mid-stream, 113 prompts of about 10K tokens, 124 tool-call prompts; temperature 0 or 0.7. 191,245 tokens out. Mode switches 32k → 64k → 32k at 20 and 40 minutes (3.62 s and 3.55 s).
- **Aux:** 1,271 embed batches and 839 reranks from a second connection, concurrently.

| | Result |
|---|---|
| Failures, `error` replies | none |
| Prefix reuse | 1,392 of 1,392 follow-up turns reused the held prefix (309,626 tokens not prefilled) |
| LLM engine fds | 66 → 67 after the first requests, then flat |
| LLM VRAM, same mode | 19,262 → 19,282 MiB in the first 10 minutes, then flat through both mode switches |
| LLM RSS | 17.0 → 17.4 GB. Almost all of it is the mmapped model (file-backed pages touched as new tokens and experts are read). Anonymous memory: 330 MiB |
| Aux RSS | 2,279 → 2,401 MiB in the first 30 minutes, then flat. Anonymous: 1,414 MiB |
| 10 more minutes on the same engines, 377 generations | LLM anonymous memory, aux anonymous memory, total RSS and fds identical at every sample |
| Shutdown | both engines exit 0 and remove their sockets |

The 1-hour run sampled total RSS; the anonymous/file split was added to `soak.py` for the confirmation run.

## Reproduce

```bash
M=~/models/inkling-2-mini/Inkling-2-Mini-UD-Q4_K_M.gguf; B=./build/release/bin
$B/doli-bench $M --mode 64k --fill 0,8192,32768,65000 --tokens 64        # alternate with the previous build
$B/doli-bench $M --mode 64k --fill 0 --tokens 16 --prefill 32768
$B/doli-bench $M --mode 64k --fill 0,32768 --profile
$B/doli-bench $M --mode 64k --fill 0,65000 --telemetry-ab 32
$B/doli-spec  $M --mode 32k --tokens 256
$B/doli-aux-bench
# soak: start both engines, then
bench/soak/soak.py --llm SOCK --llm-pid PID --aux SOCK --aux-pid PID \
  --image eval/vision/images/photo.ppm --duration 3600 --out DIR
```
