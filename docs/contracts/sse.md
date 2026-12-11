# Server-sent event streams (version 1)

Status: **frozen 2026-12-11 (M2.5)**, together with `openapi.yaml`. Producer: `doli-server` (`server/gen/chat_turn.cpp`, `server/telemetry/live_feed.cpp`). Consumer: the Phase 3 frontend. Spec: 7.3, 9. Changes after the freeze are additive only: new optional fields, new `status` states, new event types that a client may ignore. Removing or renaming a field, or changing its type, needs a new version.

The schema of each event's `data` is in `openapi.yaml`, in the `x-sse-events` map of the operation's `text/event-stream` response. `server/tests/test_api_contract.cpp` checks every recorded event against it. Fixtures recorded from real streams are in `docs/contracts/fixtures/`.

## Framing

- `Content-Type: text/event-stream`, chunked transfer, HTTP/1.1.
- Each event is `event: <name>\ndata: <one line of JSON>\n\n`. There are no `id:` or `retry:` fields, and there is no resume: a client that loses the stream reads the stored state over the REST endpoints.
- `: keep-alive` comment lines come every 15 s on every open stream. Clients skip them. They are also how the server notices a client that went away.
- Readers should accept any event name and ignore names they do not know.

## Chat turn: `POST /api/chats/{id}/messages`

The response headers carry `X-Job-Id` (the queue job, for `POST /api/generation/cancel`) and `X-User-Message-Id`. The stream ends after exactly one terminal event: `done` or `error`. The server then closes it.

### Events

| Event | When | Data (`openapi.yaml` schema) |
|---|---|---|
| `queue` | First event; again whenever the turn's place in the queue changes | `EvQueue`: `job_id`, `position` (0: next), `waiting` |
| `status` | Progress; `state` says which fields are present (table below) | `EvStatus` |
| `reasoning` | Text of the model's reasoning channel, in pieces as decoded | `EvText`: `text` |
| `token` | Text of the answer, in pieces as decoded | `EvText`: `text` |
| `tool_call` | A tool call the model made, once it is complete. Round 0 is the automatic retrieval before round 1 in project chats. | `EvToolCall`: `id`, `name`, `arguments`, `valid`, `raw` (invalid only), `round`, `message_id` (round 0) |
| `tool_result` | The tool's result, after it ran | `EvToolResult`: `id` (as the call), `name`, `round`, `ok`, `content` (what the model reads), `data` (structured), `error` (code or null), `ms`, `tokens`, `message_id` |
| `citation` | Each new passage a retrieval made citable, after its `tool_result` | `Passage`; `id` is the citation id `<document>:<line>` the answer uses as `[3:12]` |
| `stats` | Once, before `done`: the last round's figures and the turn's (`turn`, `effort`, `budget`, `tools`, `retrieval`). Before `error`, only the round's figures. | `EvStats` |
| `done` | Terminal: the turn ended normally, was cancelled, or hit a limit | `EvDone` |
| `error` | Terminal: the turn failed | `EvError` |

Concatenating `token` texts gives the round's answer, and concatenating `reasoning` texts gives its reasoning. Within a turn, rounds follow one another: the answer pieces of a round that ends in tool calls are usually empty. The stored messages (`GET /api/chats/{id}/messages`) hold the same text, split per round.

### `status` states

| `state` | Fields | Meaning |
|---|---|---|
| `waiting_for_engine` | `engine` (its state) | The LLM engine is not ready (starting or restarting) |
| `switching_mode` | `from`, `to` | The chat needs a larger context mode; the engine switches up first |
| `retrieving` | — | Project chat: automatic retrieval started |
| `retrieved` | `ms`, `passages`, `candidates`, `best_score`, `degraded`, `timings` | Automatic retrieval finished (followed by its `tool_call`, `tool_result` and `citation`s) |
| `retrieval_failed` | `message` | Automatic retrieval failed; the turn goes on without it |
| `summarising` | `messages`, `tokens`, `parts` | Old history is summarised into a pinned message (spec 7.6) |
| `summarised` | `summary_message_id`, `summary_through`, `messages` | Summary stored |
| `prompt` | — | Building the prompt |
| `round` | `round` | Round 2 or later starts, after tool results |
| `prefill` | `prompt_tokens`, `round` (after round 1), `image_tokens` (with images) | The engine started on the prompt |
| `generating` | `ttft_ms`, `round` (after round 1) | First token decoded |
| `tool` | `round`, `id`, `name` | A tool is running |
| `saving` | — | Writing the turn's messages and runs |

### Order

A turn that runs normally (recorded order; `token` and `reasoning` omitted):

```
status retrieving → tool_call(round 0) → tool_result → citation* → status retrieved   (project chats,
                                        before the turn takes the generation slot)
queue                                  (position 0, or > 0 and again as it moves up)
status waiting_for_engine?             (only when the engine is not ready)
status switching_mode?
status prompt
status summarising → status summarised (when the history is over budget)
  per round r = 1..n:
    status round                       (r > 1)
    status prefill → status generating
    reasoning* / token* / tool_call*   (interleaved as decoded)
    status saving
    per tool call of the round:        (rounds that end in tool calls)
      status tool → tool_result → citation*
      (an invalid call or unknown tool gets its tool_result with ok: false and no status tool)
stats                                  (once, for the turn: the last round's figures plus turn fields)
done
```

A failed turn ends with `stats` (when a round's generate had finished) and `error` instead.

`done.stop_reason`:

| Value | Meaning |
|---|---|
| `stop` | The model finished its answer |
| `length` | The answer reached `max_tokens` (`stats.max_tokens_clamped` says whether the context limit lowered it) |
| `context` | The engine's context filled up |
| `cancelled` | Cancelled: client closed the stream, `POST /api/generation/cancel`, or a job dropped while queued. `message_id` and `run_id` are null when nothing was generated. |
| `tool_limit` | The model still asked for tools after `agent.max_tool_rounds` rounds; the last round's text is the answer |

`done.citations` lists the passages the final answer cites. They are also stored on the final message's `citations`.

`error.code`: `context_overflow` (the conversation does not fit the chat's context mode; start a new chat or switch mode), `not_found` (the chat or message was deleted during the turn), `engine_unavailable`, `engine_disconnected` (the engine went away; it restarts on its own), `engine_timeout`, `engine_protocol`, an engine error code from `ipc.md`, `database` or `internal`. `message_id` is set when a partial assistant message was stored, with `status: error`. A `stats` event for the failed round may come first.

### Cancellation and disconnects

- Closing the connection cancels the turn: the next write fails and the job is cancelled. The generation stops within one token.
- `POST /api/generation/cancel` with `chat_id` or `job_id` ends the stream with `done` (`stop_reason: cancelled`). The partial answer is stored with `status: cancelled`.
- One turn per chat at a time. A second `POST` while one is queued or running gets 409 `chat_busy`.

## Live feed: `GET /api/live`

| Event | When | Data |
|---|---|---|
| `stats` | On connect (the last value), then once a second | `LiveStats`: `tps`, `frames`, `lost`, `ring`, `devices[]`, `engines` |
| `frame` | While tokens are decoded, at most `telemetry.live_fps` per second | `LiveFrame`: the token frame of `telemetry.md` as JSON, plus `skipped` (frames dropped since the previous `frame`) |

The live feed never ends on its own. Full-rate frames of a finished run are read from `GET /api/runs/{id}/frames` (binary, `telemetry.md` layout).
