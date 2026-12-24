# OpenAI-compatible endpoint (`/v1`)

The interface for coding agents (qwen4_spec 9.3, V0): VS Code's custom
endpoint models, and any client that speaks OpenAI's Chat Completions
format. It is a pass-through. The client owns the system prompt, the tools
and the conversation. Doli's persona, retrieval and agent loop do not apply,
and no chat rows are written.

Code: `server/chat/openai.{h,cpp}` (translation), `server/gen/api_turn.{h,cpp}`
(the queue job), `server/api/openai.{h,cpp}` (routes). Tests:
`server/tests/test_openai_units.cpp`, `server/tests/test_openai_api.cpp`.
Real-engine harness: `bench/agent/agent_replay.py`.

## Endpoints

| Method | Path | |
|---|---|---|
| GET | `/v1/models` | `{"object": "list", "data": [{"id", "object": "model", "created": 0, "owned_by": "doli"}]}`: the served model only |
| GET | `/v1/models/{id}` | the model, or 404 `model_not_found` |
| POST | `/v1/chat/completions` | Chat Completions, streaming or not |

Other `/v1/...` paths answer a JSON 404, not the web app. No authentication is
checked: the server listens on 127.0.0.1 (deploy/install.md). A client's
`Authorization: Bearer ...` header is accepted and ignored.

## Request

| Field | Handling |
|---|---|
| `model` | echoed in the response; any value is accepted (one model is served) |
| `messages` | required, non-empty; see below |
| `tools` | `[{type: "function", function: {name, description, parameters}}]`, passed to the engine's tool grammar |
| `tool_choice` | `auto` (default), `none` (drops the tools), `required` or `{type: "function", function: {name}}`: these two run as `auto`, because the grammar cannot force a call (logged) |
| `parallel_tool_calls` | accepted; the model may make several calls per answer |
| `max_completion_tokens`, `max_tokens` | output cap (the first one wins); default: settings `api.max_tokens`; capped at the context |
| `temperature` [0, 2], `top_p` (0, 1], `presence_penalty`, `frequency_penalty` [-2, 2], `seed` | over the settings' sampler (`settings.sampler`); a random seed when none is given |
| `stop` | a string or up to 4 strings; matched in the answer text (not reasoning, not tool calls); the run is cancelled at the match and `finish_reason` is `stop` |
| `reasoning_effort` | an effort name, mapped onto the model's own by rank (`ModelInfo::effort`: Inkling none…max, Qwen4 off/low/high/xhigh); default: settings `api.reasoning_effort` |
| `stream`, `stream_options.include_usage` | see Response |
| `n` | only 1 |
| `logprobs: true` | 400 (not supported) |
| `user`, `metadata`, `store`, `response_format`, `top_logprobs`, `logit_bias`, `service_tier`, `prediction`, `modalities` | accepted and ignored |
| anything else | 400, `param` naming the field |

Messages:

- `system` and `developer`: text, or an array of text parts (joined with
  newlines). Both become the engine's `system` role.
- `user`: text, or parts: `{type: "text", text}` and
  `{type: "image_url", image_url: {url}}`. Only `data:` URLs (base64) are
  accepted; the server fetches nothing. Images are decoded, resized to the
  served model's tiles under settings `vision.max_image_tokens`, and sent
  as engine images. At most 8 images reach the model: the newest 8 are kept
  and older ones become the text `[an earlier image, omitted]`. 400 when the
  served model has no vision.
- `assistant`: `content` (string, parts or null), `tool_calls`
  (`function.arguments` is a JSON string; 400 if it does not parse to an
  object), `reasoning_content` (or `reasoning`) when the client sends it back.
- `tool`: `tool_call_id`, `content`. The call's name is looked up from the
  earlier assistant message with that id (the engine's templates need it).

## Response

Non-streaming: a `chat.completion` object:

```json
{"id": "chatcmpl-…", "object": "chat.completion", "created": 1766570000, "model": "<as requested>",
 "choices": [{"index": 0, "logprobs": null, "finish_reason": "stop|length|tool_calls",
              "message": {"role": "assistant", "content": "…" , "reasoning_content": "…",
                          "tool_calls": [{"id": "call_12_1", "type": "function",
                                          "function": {"name": "read_file", "arguments": "{\"filePath\":…}"}}]}}],
 "usage": {…}}
```

`content` is null when the answer is only tool calls. `reasoning_content` is
present when the model reasoned.

Streaming (`stream: true`): `text/event-stream` with bare `data:` lines (no
event names), as OpenAI sends them. The response headers go out at once and
`: keep-alive` comments follow every 15 s, so a client sees bytes while a long
prompt is prefilled (a cold 50k-token prompt takes 30–50 s).

- The first chunk's delta carries `role: "assistant"`.
- Reasoning streams as `delta.reasoning_content`, the answer as `delta.content`.
- A tool call arrives whole in one chunk:
  `delta.tool_calls: [{index, id, type: "function", function: {name, arguments}}]`
  (`arguments` the complete JSON string). Clients that concatenate
  argument fragments by `index` get the same result.
- The last choice chunk has an empty delta and the `finish_reason`.
- With `stream_options.include_usage`: one more chunk with `choices: []` and `usage`.
- Then `data: [DONE]`.

A tool call that did not parse (the grammar was violated) reaches the client
as answer text, so nothing is silently lost; `finish_reason` counts only valid
calls.

`finish_reason`: `length` when the output cap or the context ended the answer,
`tool_calls` when the answer made at least one valid call, `stop` otherwise
(including a matched stop sequence).

`usage`:

```json
{"prompt_tokens": 50217, "completion_tokens": 161, "total_tokens": 50378,
 "prompt_tokens_details": {"cached_tokens": 50119},
 "completion_tokens_details": {"reasoning_tokens": 120}}
```

`cached_tokens` are the prompt tokens the engine reused from the previous
request (prefix reuse); `reasoning_tokens` count the output's reasoning
channel.

## Errors

OpenAI's shape, with HTTP 400 for bad requests and 503 when the engine is
unavailable:

```json
{"error": {"message": "temperature: must be in [0, 2]", "type": "invalid_request_error",
           "param": "temperature", "code": null}}
```

Engine failures use `type: "server_error"` and the engine's error code
(`engine_unavailable`, `engine_disconnected`, `context_overflow`, …). An
error after a stream has begun is sent as a `data:` line holding the error
object, then `[DONE]`.

## Serving

- Requests share the generation queue with chat turns, one at a time.
- They run in the model's API context mode, settings `api.context_mode`:
  Qwen4 `1m`, Inkling `128k` (Q4 decision 1). When the engine holds a
  smaller mode, the request switches it up (5–15 s, once). It never switches
  down: chats run fine in the larger mode. An engine without that mode (the
  CPU configuration) uses its largest.
- Prefix reuse: the engine keeps the last request's tokens. When the next
  request renders to the same prefix, only the new tail is prefilled.
  Agent clients often send earlier assistant messages back without their
  `reasoning_content`, and the template then renders a different prefix. The
  server keeps the reasoning of the last 256 answers, keyed by the answer's
  first tool call id or its text, and puts it back into such messages, so
  reuse holds (V0 report).
- A client that disconnects cancels its generation.
- Every request is recorded as a run: `source = 'api'`, `kind = 'chat'`,
  `chat_id` null, with its telemetry, timings (plus `reasoning_tokens`),
  model and mode. The runs list and analytics include it (filter by
  `source`).
- **Agent sessions** (openapi 1.2.0, migration 0008). A request that carries
  an earlier answer (matched like the reasoning memory: the first tool
  call's id, or the answer text; the newest such message wins) continues
  that answer's session: its run's `session_of` is the session's first run,
  and `round` counts the request's assistant messages plus one. Otherwise
  the request starts a session of its own (`session_of` = its own id). The
  link is kept in memory for the last 1,024 answers, so after a restart a
  continuing conversation starts a new session. `GET /api/runs?session_of=N`
  lists a session's requests; the Runs page groups them.

## Settings (`/api/settings`, group `api`)

| Key | Default | Range |
|---|---|---|
| `api.context_mode` | the model's largest mode (Qwen4 `1m`, Inkling `128k`) | the served model's modes |
| `api.reasoning_effort` | Qwen4 `high`, Inkling `medium` | the model's efforts |
| `api.max_tokens` | Qwen4 32768, Inkling 8192 | 16–131072 |

Per model profile, like the other model settings.

## VS Code

`GET /api/system` → `model.vscode_entry` is a ready-made model entry for
`chatLanguageModels.json`, shown on the System page with a copy button. It
goes in the `models` list of a provider group whose `vendor` is
`customendpoint` (VS Code keeps `vendor`, `name` and `apiKey` on the group):

```json
{"id": "qwen4-35b-a3b", "name": "Doli Qwen4 35B-A3B",
 "url": "http://127.0.0.1:8420/v1/chat/completions", "apiType": "chat-completions", "streaming": true,
 "toolCalling": true, "vision": true, "contextWindow": 1048576,
 "maxInputTokens": 1015808, "maxOutputTokens": 32768, "thinking": true,
 "supportsReasoningEffort": ["high", "off", "low", "xhigh"],
 "reasoningEffortFormat": "chat-completions", "editTools": ["find-replace"]}
```

`url` is the full endpoint, as VS Code's documentation recommends (a base URL
also works: VS Code appends `/v1/chat/completions`). The window is
the API mode's length, and the input gets what the output cap leaves.
`supportsReasoningEffort` lists `api.reasoning_effort` first and the rest in
the model's order: VS Code sends the first value until the user picks one
(decided 2026-12-24: Qwen4 agents start at `high`).

`editTools` is set per model where a session showed which edit tool it drives
reliably (Qwen4: `find-replace`); without it VS Code tries several.

What VS Code does with it (V0 session, VS Code 1.142): it reads
`delta.reasoning_content` and shows it; within a turn it sends reasoning back
as both `reasoning_content` and `reasoning`, and the parser accepts either. It
sends `reasoning_effort` on every request, the first `supportsReasoningEffort`
value until the user picks one in the Thinking Effort picker. A changed effort
or tool list changes the head of the prompt, so that request prefills in full.

Development: with `DOLI_OPENAI_TRACE_DIR` set, the server writes each
`/v1/chat/completions` request body to that directory as `NNNNN.json`.
