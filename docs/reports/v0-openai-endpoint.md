# V0 report: the OpenAI-compatible endpoint for coding agents

Branch `engine-build/qwen4`, 2026-12-24. Spec: `docs/qwen4_spec.md` section 9.3 and the V0 row of section 14. Contract: `docs/contracts/openai.md`. Nothing is committed; the changes are in the working tree for review.

## Exit criteria

| Criterion | Result |
|---|---|
| Agent end-to-end under both models | **Met with a scripted agent; the VS Code session is open (decision 1).** `bench/agent/agent_replay.py` drives the endpoint the way an agent client does: a long system prompt, VS Code-shaped tools that run for real on a scratch workspace, streamed requests, and the whole conversation resent every round. Three tasks pass under Inkling and under Qwen4: fixing a failing test in a small repo, reading a terminal screenshot, and fixing one function in a 50k-token attached module. A real VS Code session has not been run: it needs your VS Code configuration or a window on your desktop. |
| Prefix-reuse report | **Met** (Measurements). After the first request, every round reuses 92–99.9% of its prompt under both models. The rest is the new tool results. One finding needed a fix: clients that drop `reasoning_content` broke reuse (Findings 1). |
| VS Code timeout `[verify]` | **Partly.** Headers and a comment go out at once and keep-alive comments every 15 s, measured through a 29 s cold prefill, so no idle timeout can fire. Whether VS Code has a total or first-token limit needs the real session. |
| VS Code reasoning-field `[verify]` | **Open (decisions 1, 2).** Reasoning streams as `delta.reasoning_content`, never inside `content`. Whether VS Code shows it, ignores it or sends it back is still unknown. The server no longer depends on the answer (Findings 1). |
| Keep-alive, `/v1/models`, the VS Code entry | **Met.** |
| Runs recorded with `source='api'` and no chat rows | **Met** (tested). |
| Regressions | **Met.** Non-GPU tests 357/357 (`ctest -LE gpu`). GPU server turn tests 16/16 (both models). Web: unit tests 134/134, mock e2e 43/43. |

## What was built

### Translation (`server/chat/openai.{h,cpp}`)

A pure layer with no I/O, unit tested (`test_openai_units`, 9 tests).

- **Requests.** `parse_chat_request` turns a Chat Completions body into engine messages:
  - `system` and `developer` become system text;
  - user text and `image_url` parts become engine content parts;
  - assistant `tool_calls` arguments are parsed from their JSON string;
  - tool results get the name of the call their `tool_call_id` refers to.
- **Images.** Only `data:` URLs are accepted. The newest 8 reach the model and older ones become a note.
- **Fields.** Every documented field is validated or accepted and ignored. Unknown fields get a 400 that names them.
- **Responses.** `CompletionBuilder` turns the engine's structured callbacks into chunks or a whole completion:
  - the role goes on the first chunk; reasoning goes in `reasoning_content`;
  - answer text is held back while it could still be the start of a stop sequence, never splitting a UTF-8 character;
  - each tool call comes as one whole chunk; calls that failed to parse come as text;
  - finish reasons are `stop`, `length` or `tool_calls`; the usage chunk carries `cached_tokens` (reused) and `reasoning_tokens`.
- **Errors** use OpenAI's shape (`ApiError`).
- **`ReasoningMemo`** (Findings 1).

### The job (`server/gen/api_turn.{h,cpp}`)

`ApiTurnJob` runs on the generation queue like a chat turn:

1. It waits for the LLM engine.
2. It switches the engine up to `api.context_mode` when the engine holds a smaller mode. It never switches down, and an engine that lacks the mode uses its largest.
3. It maps the effort through `ModelInfo::effort` and lays the request's sampling over the settings' sampler.
4. It restores omitted reasoning, then generates from `messages`. The engine renders the prompt and reuses the prefix.

A matched stop sequence or a client that disconnects cancels the run. The run is recorded with `source='api'`, `kind='chat'`, no chat, and its telemetry, which goes to the aggregator.

The chats' default mode (`settings.context_mode`) is left alone. `GET /api/system` now reports the mode the engine actually runs in, so the System page stays truthful after an agent request has switched it up.

The generate and run-record helpers moved out of `chat_turn.cpp` into `server/gen/generate.{h,cpp}`, which both jobs share. `insert_run` gained `source` and an optional chat.

### Routes (`server/api/openai.{h,cpp}`)

- `GET /v1/models`, `GET /v1/models/{id}` and `POST /v1/chat/completions`.
- Body parsing, image decoding and resizing run off the event loop.
- Streams use bare `data:` lines (the new `SseStream::data`) and end with `data: [DONE]`. Chunks produced before the SSE connection opens are buffered.
- Unknown `/v1/...` paths get a JSON 404 instead of the web app.
- The fields present in each request (names only) are logged at debug level, for the VS Code session.

### Settings (`api` group)

| Key | Inkling | Qwen4 |
|---|---|---|
| `api.context_mode` | 128k | 1m (Q4 decision 1) |
| `api.reasoning_effort` | medium | high |
| `api.max_tokens` | 8192 | 32768 |

The settings are per model profile and validated like their chat counterparts. They are in openapi (`Settings.api`), the REST fixture, the mock server, and the web app's Settings page as the group "Agents (OpenAI API)", with the labels "Agent context mode", "Agent reasoning effort" and "Agent max output tokens".

### The VS Code entry

`ModelInfo::vscode_entry` now follows VS Code's documented fields:

- `url` is the base URL (VS Code appends `/v1/chat/completions`);
- `streaming`, `toolCalling`, `vision` and `thinking`;
- `contextWindow` is the API mode's length, and `maxInputTokens` is that window minus `maxOutputTokens` (which is `api.max_tokens`);
- `supportsReasoningEffort` lists the model's effort names, with `reasoningEffortFormat: "chat-completions"`;
- `editTools` is left out until the real session shows which edit tool works best.

The System page shows the entry, as before.

### Tests

- `test_openai_units` (unit, 9 tests): role mapping, image cap, sampling and limits, errors, stop sequences split across deltas, UTF-8 holdback, tool and invalid calls, the memo, usage.
- `test_openai_api` (db, 11 tests, the real server binary with the fake engine):
  - models; non-streaming completion recorded as an api run; stream framing with usage and `[DONE]`;
  - tool-call round trip with the reasoning omitted and reuse checked; streamed tool calls;
  - images and refused remote URLs; stop sequences; `length`;
  - client disconnect cancels; OpenAI error bodies; switching up to the API mode without touching the chats' default.
- The test HTTP client accepts `data: [DONE]`.

## Measurements

Scratch server (port 8421, scratch database `doli_q7_e2e`), both cards, `bench/agent/agent_replay.py`, temperature 0.1, the model's default API effort. TTFT is the time to the first streamed delta. Each round's new tokens are mostly the previous round's tool results.

### Agent tasks

| Model | Task | Passed | Rounds | First request: prompt, TTFT | Later rounds: reused | Later rounds: TTFT | Decode |
|---|---|---|---|---|---|---|---|
| Inkling (128k) | fix a failing test | yes | 5 | 1.6k, 0.9–1.1 s (4.7 s with the 64k→128k switch) | 92.7% | 0.21–0.85 s | 69–104 tok/s |
| Inkling | terminal screenshot | yes | 1 | 2.2k with image, 2.5 s | — | — | 71 tok/s |
| Inkling | 50k-token attached module | yes | 5 | 53.2k, 32.5 s | 99.8% | 0.21–2.2 s | 59–61 tok/s |
| Qwen4 (1m) | fix a failing test | yes | 6 | 1.5k, 9.7 s (with the 256k→1m switch) | 95.3% | 0.34–0.90 s | 87–168 tok/s |
| Qwen4 | terminal screenshot | yes | 1 | 2.4k with image (1.4k reused from the parked system prompt), 1.3 s | — | — | 83 tok/s |
| Qwen4 | 50k-token attached module | yes | 5 | 50.0k, 46–48 s | 99.9% | 0.30–0.83 s | 89–118 tok/s |

All three agents finished their tasks unaided:
- Inkling edited with a shell command.
- Qwen4 used `replace_string_in_file`.
- In a first run of the large task, the harness's own test expected the wrong value. Qwen4 fixed the real bug, checked all 600 functions against their docstrings, and reported that the test looked wrong instead of forcing it to pass.

### Prefix reuse when the client drops reasoning (Findings 1)

Inkling, the fix task, with the client sending assistant messages back without `reasoning_content`:

| | Round 2 | Round 3 | Round 4 | Round 5 |
|---|---|---|---|---|
| Before the memo: reused, TTFT | 0, 1.55 s | 1,810, 0.28 s | 0, 1.23 s | 0, 1.29 s |
| With the memo: reused, TTFT | 1,658, 0.84 s | 1,830, 0.31 s | 2,165, 0.31 s | 2,581, 0.22 s |

At 2k tokens the loss is about 1 s a round. At agent sizes it is the whole prefill: 30–48 s a round at 50k tokens.

### Qwen4: 1m against 256k for agents

The 50k-token task, back to back on the same server:

| Mode | Cold prefill (TTFT) | Decode |
|---|---|---|
| 256k | 45.4 s, 45.5 s | 104–119 tok/s |
| 1m (nvfp4 global KV) | 46.3 s, about 49 s | 62–119 tok/s (noisy) |

At this size 1m costs nothing measurable, so the Q4 decision stands. One earlier 256k run measured 71.5 s and 29–38 tok/s. Repeating it after the same kind of switch gave normal numbers, so that run was interference on the shared cards and is not counted.

### Keep-alive through a cold prefill

Inkling, a fresh 53k-token prompt, streamed:
- headers and `: doli` at 0.00 s;
- `: keep-alive` at 9.1 s and 24.1 s (a 15 s timer shared by all streams);
- the answer and `[DONE]` at 29.3 s.

A client never waits more than 15 s without bytes.

### GPU server turn tests

`ctest -L gpu -R 'EngineTurn|Latency|RagEndToEnd' -j1`: 16/16 pass. That is the chat turn on the real engines under both models (reuse, cancel, engine kill, CUDA fault, aggregates and replay, native tool calls, summary), the latency test and RAG end to end. They were rerun because the generate and run-record code moved to `gen/generate.cpp`.

## Findings

1. **Agent clients that drop `reasoning_content` defeat prefix reuse.** The engine reuses only an exact held prefix: the recurrent state of both models cannot be truncated to an arbitrary point. The templates render an earlier assistant message's reasoning, so when the client sends the message back without it, the prompt differs from the point of that message, and everything after it is prefilled again. The server now keeps the reasoning of the last 256 answers, keyed by the first tool call's id (unique per generation) or by the answer text, and puts it back into messages that lack it. Reuse is then the same whether or not the client cooperates. Answers that were cut by a stop sequence, or whose invalid calls reached the client as text, re-render differently and still miss. Both are rare.
2. **One agent request used to change the chats' default mode.** Switching up for an agent request wrote `settings.context_mode`, as the chat turn does when a chat needs more. That would have made new Doli chats 1m after any VS Code request, against Q4 decision 1 (chats 256k). The agent job now leaves the setting alone, and `/api/system` reports the engine's real mode.
3. **Before the LLM engine's hello, the VS Code entry says `vision: false` for Qwen4** (the profile has no capabilities until the engine reports). This lasts a few seconds at startup, and the page already marks the model block "the engine has not reported yet". Left as is.
4. **Tool calls stream whole.** The structured events deliver a call once its arguments are complete, so a client shows a call only when it is ready. The OpenAI format allows this. A side effect is that the harness's tokens-per-second figure for answers that are only tool calls is meaningless; those rows are left out of the decode column.
5. **`tool_choice: "required"` and named functions run as `auto`.** The engine's tool grammar can allow calls but not force one. This is logged per request and documented.

## Decisions for you

1. **The real VS Code session.** It resolves the remaining `[verify]` items: the request shape (the server logs field names at debug), whether reasoning is shown, any total timeout, whether the system prompt stays stable between rounds, and which `editTools` value to set. Options:
   - **a) You run it:** paste the System page's entry into your `chatLanguageModels.json`, point it at `doli-server`, and run an agent task. I then read the server log and finish the entry and the report.
   - **b) I run it in an isolated VS Code profile** (`--user-data-dir` under the scratchpad). Your configuration stays untouched, but a VS Code window opens on your desktop, and the model may need to be picked in the UI.
   - **c) I add the entry to your own `chatLanguageModels.json`** and launch `code chat --mode agent`.

   I recommend a) or b).
2. **The reasoning field.** It is `reasoning_content` (the DeepSeek and vLLM convention). Some clients read `reasoning` instead. I recommend keeping `reasoning_content` alone until the VS Code session shows what it reads: sending both makes some clients show the reasoning twice.
3. **Chats after an agent session.** After an agent request, Qwen4 stays in 1m (nvfp4 global KV) until something switches it, so Doli chats run in 1m too. At 50k tokens speed is the same (Measurements), and the Q3 quality check accepted nvfp4. The alternative is that a chat turn switches back to 256k when it finds the engine in the agent mode, costing about 5–6 s at each change between VS Code and Doli chat. I recommend leaving it as is.
4. **`tool_choice` forcing** (Findings 5). Leave it as `auto` for now, or add a forcing mode to the engine's tool grammar later? I recommend leaving it: VS Code's agent sends `auto`.
