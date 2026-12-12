# API fixtures

These are real exchanges with `doli-server`, recorded from the real engines by
`server/tests/test_fixtures_engine.cpp` (label `gpu`). Use them to build and
test clients without a GPU. Each one is checked against
[`../openapi.yaml`](../openapi.yaml) and [`../sse.md`](../sse.md) when it is
recorded. The GPU test tier records them into
`build/release/contract/fixtures/`, so a test run never changes this
directory. To refresh the committed set (this replaces the directory):

    DOLI_FIXTURES_DIR=docs/contracts/fixtures build/release/tests/test_fixtures_engine

The project "Workshop" is built from `eval/doli/reference`. Paths under the
user's home directory are written as `~`. Ids, timings, token counts and model
text change from one recording to the next. The shape of each exchange does
not.

## `sse/`: event streams, byte for byte as sent

| File | What it is |
|---|---|
| `chat-adhoc.sse` | A turn in a chat that has no project: queue, prompt, prefill, generating, reasoning and token deltas, saving, stats, done. |
| `chat-project.sse` | A turn in a project chat: automatic retrieval (`status retrieving`, `tool_call`/`tool_result` round 0, citations, `status retrieved`), then model tool calls over two rounds (`rag_search`, `doc_read`, `table_query`) and the answer. |
| `chat-project-followup.sse` | The second turn in the same chat, which has history. |
| `chat-cancelled.sse` | A turn cancelled after about 30 tokens with `POST /api/generation/cancel`. It ends with `done` and `stop_reason: cancelled`. |
| `live.sse` | `GET /api/live` during a turn: `stats` on connect and every second, plus `frame` events. This recording stops after 16 frames. |

## `rest/`: JSON bodies (indented; arrays of numbers kept on one line)

| File | Request |
|---|---|
| `health.json`, `system.json`, `queue.json`, `settings.json`, `prompts.json` | `GET /api/health`, `/api/system`, `/api/queue`, `/api/settings`, `/api/prompts` |
| `chat.json`, `chats.json` | `POST /api/chats`, `GET /api/chats` |
| `messages-adhoc.json`, `messages-project.json` | `GET /api/chats/{id}/messages`, including the stored `tool` messages and citations |
| `documents-upload.json`, `documents.json`, `document.json` | `POST` and `GET /api/projects/{id}/documents`, `GET …/documents/{doc_id}` |
| `tables.json`, `table.json` | `GET /api/projects/{id}/tables` and `…/tables/{name}` |
| `search.json` | `POST /api/projects/{id}/search`, with retrieval timings |
| `runs.json`, `run.json` | `GET /api/runs` and `/api/runs/{id}` |
| `analytics-*.json` | `GET /api/analytics/{experts,coactivation,loop,throughput}` over the recorded runs |
| `evals.json` | `GET /api/evals` |

## `frames/`: telemetry frames

| File | What it is |
|---|---|
| `index.json` | The request and the `X-Frame-*` response headers (frame size, start, count, total, version) that go with the binary file. |
| `run-adhoc-0-128.bin` | `GET /api/runs/{id}/frames?start=0&count=128`: the raw frame records (format in the OpenAPI description of that operation). |
