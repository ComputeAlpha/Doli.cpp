# V0 report: the OpenAI-compatible endpoint for coding agents

Branch `engine-build/qwen4`, 2026-12-24. Spec: `docs/qwen4_spec.md` section 9.3 and the V0 row of section 14. Contract: `docs/contracts/openai.md`. Nothing is committed; the changes are in the working tree for review.

## Exit criteria

| Criterion | Result |
|---|---|
| Agent end-to-end under both models | **Met.** `bench/agent/agent_replay.py` drives the endpoint the way an agent client does: a long system prompt, VS Code-shaped tools that run for real on a scratch workspace, streamed requests, and the whole conversation resent every round. Three tasks pass under Inkling and under Qwen4: fixing a failing test in a small repo, reading a terminal screenshot, and fixing one function in a 50k-token attached module. The real VS Code session then ran under Qwen4 (decision 1 of the first version: you drove it): VS Code's agent fixed both bugs in the scratch workspace, one character each, and the tests pass (VS Code session, below). Inkling was not run in VS Code; its scripted runs stand. |
| Prefix-reuse report | **Met** (Measurements). After the first request, every round reuses 92–99.9% of its prompt under both models with the scripted agent, and 96–99.9% in the VS Code session. Full prefills in VS Code came only from the client changing the prompt's head: its tool list grew (MCP tools loaded later), the effort changed, or it sent its own summarisation request (Findings 6). |
| VS Code timeout `[verify]` | **Met.** No timeout: VS Code waited through a 57 s first token (22k-token prompt plus the switch to `1m`) and through a 443 s answer of 19,639 tokens at effort xhigh. Keep-alive comments go out every 15 s. |
| VS Code reasoning-field `[verify]` | **Met.** VS Code reads `delta.reasoning_content` and shows the reasoning (low and xhigh tried). Within a turn it sends the reasoning back on its assistant messages, in both `reasoning_content` and `reasoning` (the parser takes either); a later turn's request drops it, which the Qwen4 template does too (reasoning survives only after the last user message). |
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

- it is one model for the `models` list of a `customendpoint` provider group, which carries `vendor` and `apiKey` (corrected before the VS Code session; the first version put `vendor` on the model);
- `url` is the full endpoint, `…/v1/chat/completions`, as VS Code's docs recommend;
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

### The VS Code session (Qwen4)

VS Code 1.142, Local harness, Chat Completions, entry from the System page on a scratch server (`1m` for agents, scratch database). 31 requests were saved whole with `DOLI_OPENAI_TRACE_DIR` (a development switch, below).

- **Request shape.** `model`, `messages`, `tools`, `stream` with `stream_options.include_usage`, `n: 1`, `top_p: 1`, `max_completion_tokens` (the entry's 32,768) and `reasoning_effort`. 55 tools at first (76 once Pylance's MCP tools loaded, 79 later); the system prompt is about 20k characters. Context comes as extra user turns (`<environment_info>`, `<context>`, `<reminderInstructions>`).
- **Prompt stability.** Every request extended the previous one exactly, except where noted in Findings 6.
- **The task.** "The tests in this workspace fail…": 21 requests, `read_file` 13 times, `run_in_terminal` 10, `replace_string_in_file` 6 (all 6 applied), result one character in `calc.py` and one in `units.py`, 3/3 tests pass.

| Requests | Prompt tokens | Reused | Time per request |
|---|---|---|---|
| First (switch 256k → 1m, cold) | 22,153 | 0 | 57 s to the first token (prefill 36 s) |
| The next 20 tool rounds | 22.6k–30.9k | 96–99.8% | 1.3–7 s |
| Follow-up after 21 MCP tools appeared | 42,826 | 0 | 48 s |
| Effort changed off → low | 43,437 | 0 | 57 s |
| Low, three tool rounds | 44.3k–45.1k | 99% | 0.9–5 s |
| VS Code's summarisation request | 42,073 | 8,192 | 60 s |
| New chat at xhigh, then its rounds | 35.5k–57.8k | 0, then 99.9%, 99.9%, 28% | 64 s; 443 s (19,639 out); 3 s; 192 s (10,506 out) |

- **Effort.** VS Code shows a Thinking Effort picker from `supportsReasoningEffort`. Until you picked one it sent `off`, the first value in the list (Decision 1). At xhigh the longest answer was 19,639 tokens, within the 32,768 cap, and ended by itself.
- **`editTools`.** The model drove `replace_string_in_file` reliably, so the Qwen4 entry now sets `"editTools": ["find-replace"]`. Inkling's entry leaves it out (VS Code then tries several).

Changes made for the session:
- **The entry's shape.** VS Code's file keeps `vendor`, `name` and `apiKey` on a provider group with a `models` list; the first entry put `vendor` on the model. The entry is now one model for that list, with the full `…/v1/chat/completions` URL, and the System page says where it goes.
- **`DOLI_OPENAI_TRACE_DIR`.** When set, the server writes each `/v1/chat/completions` body to that directory, whole. Development only; it is off unless the variable is set.

## Findings

1. **Agent clients that drop `reasoning_content` defeat prefix reuse.** The engine reuses only an exact held prefix: the recurrent state of both models cannot be truncated to an arbitrary point. The templates render an earlier assistant message's reasoning, so when the client sends the message back without it, the prompt differs from the point of that message, and everything after it is prefilled again. The server now keeps the reasoning of the last 256 answers, keyed by the first tool call's id (unique per generation) or by the answer text, and puts it back into messages that lack it. Reuse is then the same whether or not the client cooperates. Answers that were cut by a stop sequence, or whose invalid calls reached the client as text, re-render differently and still miss. Both are rare.
2. **One agent request used to change the chats' default mode.** Switching up for an agent request wrote `settings.context_mode`, as the chat turn does when a chat needs more. That would have made new Doli chats 1m after any VS Code request, against Q4 decision 1 (chats 256k). The agent job now leaves the setting alone, and `/api/system` reports the engine's real mode.
3. **Before the LLM engine's hello, the VS Code entry says `vision: false` for Qwen4** (the profile has no capabilities until the engine reports). This lasts a few seconds at startup, and the page already marks the model block "the engine has not reported yet". Left as is.
4. **Tool calls stream whole.** The structured events deliver a call once its arguments are complete, so a client shows a call only when it is ready. The OpenAI format allows this. A side effect is that the harness's tokens-per-second figure for answers that are only tool calls is meaningless; those rows are left out of the decode column.
5. **`tool_choice: "required"` and named functions run as `auto`.** The engine's tool grammar can allow calls but not force one. This is logged per request and documented.
6. **In VS Code, full prefills come from the prompt's head changing, not from the conversation.** Qwen4's format starts with the effort line and then the tools, so a new effort or a grown tool list changes the first tokens and nothing can be reused: 43–57 s at 43k tokens. VS Code adds tools as extensions' MCP servers start (55 → 76 → 79 in one session), and it sends its own summarisation request with a different system prompt. Each happens a few times per session; the rounds between reuse 96–99.9%. Moving the effort line or the tools would depart from the format the model was trained on, so it is left as is and documented.

## Decisions for you

1. **The default effort VS Code sends.** VS Code sends the first value of `supportsReasoningEffort` until the user picks one, so the Qwen4 entry starts agents with effort `off` (the engine's order is `off, low, high, xhigh`). Options: a) list the agent effort setting (`api.reasoning_effort`, Qwen4 `high`) first, so a new user starts there; b) keep the engine's order, so agents start fast and the user raises it. *Recommended:* a), with the order otherwise rising. The xhigh run shows a long answer costs minutes (443 s), so `high` is the useful start, and `off` stays one click away. **Decided 2026-12-24: a), done in U0** (the entry lists `high, off, low, xhigh`).
2. **Reasoning field.** Resolved by the session: VS Code reads `reasoning_content`. *Recommended:* keep sending only that field.
3. **Chats after an agent session.** After an agent request, Qwen4 stays in 1m (nvfp4 global KV) until something switches it, so Doli chats run in 1m too. At 50k tokens speed is the same (Measurements), and the Q3 quality check accepted nvfp4. The alternative is that a chat turn switches back to 256k when it finds the engine in the agent mode, costing about 5–6 s at each change between VS Code and Doli chat. *Recommended:* leave it as is.
4. **`tool_choice` forcing** (Findings 5). Leave it as `auto` for now, or add a forcing mode to the engine's tool grammar later? *Recommended:* leave it; VS Code's agent sent no `tool_choice` at all.
5. **VS Code under Inkling.** The scripted agent passes under Inkling, but VS Code has only run against Qwen4. *Recommended:* skip it unless you plan to use Inkling for agents; Qwen4 at `1m` is the agent model.
