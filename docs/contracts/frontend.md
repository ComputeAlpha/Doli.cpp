# The API as the frontend uses it (Phase 3)

Status: **final for Phase 3, 2026-12-11.** This guide is the entry point to the contracts for the Phase 3 web app (`web/`). It does not add to them. If this guide disagrees with [`openapi.yaml`](openapi.yaml) (API version 1.0.0) or [`sse.md`](sse.md) (version 1), those files are correct. Both were frozen at the end of Phase 2 (M2.5) and are checked against the running server by `server/tests/test_api_contract.cpp`. Spec: sections 7.3 and 9.

## 1. Change rules during Phase 3

These are the rules M2.5 proposed (its decision 1). They apply from the start of Phase 3:

| Change | Allowed? |
|---|---|
| Add a field, event, `status` state, enum value or endpoint | Yes. Change `openapi.yaml` and `sse.md` in the same commit, and `test_api_contract` must pass. |
| Rename or remove anything, or change a type | Only after the user decides. It also needs a version bump (`info.version` / the `sse.md` version) and a note in the PR. |
| Frontend reading a response | Ignore fields and events you do not know. Do not assume an enum is complete: show unknown values as plain text. |
| Frontend sending a request | Send only the fields the schema lists. The server answers an unknown field with **400** (`additionalProperties: false`). |

The app generates its types from `openapi.yaml` with `openapi-typescript` (`npm run gen:api` in `web/`, which writes `web/src/api/schema.d.ts`). The M2.5 stub `docs/contracts/ts-client` was deleted in M3.0 (M2.5 decision 5). `npm run check` regenerates the types, type-checks and runs the Vitest suite, so a contract change that breaks the app fails there. CTest runs it as `contract_web_client`.

## 2. Connection

| | Development | Production |
|---|---|---|
| Server | `doli-server` on `http://127.0.0.1:8420` | the same |
| App | Vite dev server (`http://127.0.0.1:5173`). It proxies `/api` to 8420, so requests are same-origin. | Static build served by `doli-server` (M3.5) |
| Without a GPU or server | Mock mode replays `fixtures/` (section 7) | — |

The server has **no CORS headers and no authentication.** It binds to 127.0.0.1. The app must always reach `/api` from the same origin, either through the dev proxy or because the server serves the app. Do not set a base URL to another origin. Since M3.5 the server serves the built app (`web/dist`, config `web_root`): files under `/assets/` are cached as immutable, and any other path outside `/api` gets `index.html`, so client routes survive a reload. Unknown `/api` paths answer a JSON 404. The page carries a Content-Security-Policy (same origin only; `unsafe-eval` for regl's compiled draw commands). A rebuilt app needs a server restart.

## 3. Conventions

- **Bodies:** JSON, except for uploads (multipart), images and run frames (binary).
- **Errors:** every 4xx/5xx is `{"error": {"code", "message"}}`. Branch on `code`, never on `message`. The codes and how to show them:

| Code (status) | Show as |
|---|---|
| `bad_request` (400), `bad_image`, `too_many_images` | Inline on the form or composer |
| `not_found` (404) | The item is gone: remove it from the cache and go back to its list |
| `conflict` / `chat_busy` (409) | "Busy": a turn is already running, or the name is taken |
| `unavailable` (503) | That feature is not running (an engine is disabled or the evaluation runner is off) |
| `database_unavailable` (503) | Global banner: "Database unavailable". Retry with backoff, and read `/api/health` meanwhile. It arrives after at most `database.timeout_ms` (5 s). |
| `database`, `internal` (500) | Toast with the message |

- **Ids** are positive 64-bit integers. They fit in a JS `number` below 2^53, which is far more than this database will use.
- **Times** are RFC 3339 with an offset. Parse them with `Date`.
- **Lists:** `GET /api/chats` takes `limit` (default 50, max 500) and `offset`. `GET /api/runs` takes `limit` (max 1000) and `offset`. Other lists come back whole.
- **Health:** `GET /api/health` always answers **200**. Read `status` (`ok` | `degraded`) and the parts under it (M2.5 decision 3).

## 4. Screens and their endpoints

`→` marks a server-sent event stream. Where the server has no push, the polling interval is the app's choice. The values below are the starting points.

### Chat (M3.1)

| Need | Call |
|---|---|
| Chat list, ad hoc and per project | `GET /api/chats?project_id=` · `GET /api/projects` |
| New chat, rename, context mode, effort, web search | `POST /api/chats` (ChatFields; with `project_id` it is a project chat) · `PATCH /api/chats/{id}` · `DELETE /api/chats/{id}` |
| History | `GET /api/chats/{id}/messages`: user messages, assistant rounds, `tool` messages and pinned summaries, in id order. Group them into turns by `turn_of`/`round`. |
| Send, with images | → `POST /api/chats/{id}/messages`, as JSON (`NewMessage`) or multipart (`content`, `options` = JSON of the other fields, `files`). A chat holds at most 8 images. |
| Streamed answer, reasoning, tool cards, citations | Events of that stream (section 5) |
| Citation chip → source chunk | `citation` events and `Message.citations` give the `Passage` (`document_id`, `line_start`/`line_end`, `chunk_id`). Open `GET /api/documents/{document_id}` at those lines. |
| Image thumbnails | `Image.url` (`GET /api/images/{id}`) |
| Cancel | Abort the fetch, or `POST /api/generation/cancel {chat_id}` / `{job_id}`. The job id comes from the `X-Job-Id` header or the `queue` event. |
| Queue state | `queue` events for this turn. For all turns, `GET /api/queue` (poll every 2 s while it is visible). |
| Live TPS and context meter | → `GET /api/live` `stats.tps`. Context: `status prefill.prompt_tokens` and `stats` against the chat's `context_mode`. |

### Projects and Library (M3.2)

| Need | Call |
|---|---|
| Project CRUD | `GET/POST /api/projects`, `GET/PATCH/DELETE /api/projects/{id}` |
| Folder drag and drop (`.md`/`.mdx`) | `POST /api/projects/{id}/documents`, multipart with `files`, `paths` (a JSON array of relative paths, one per file, so folder paths are kept) and an optional `prefix`. The JSON form takes at most 500 documents per request. Answers **202**. One file that is not Markdown, not UTF-8 or over 4 MiB fails the whole request (400), and a body over 64 MiB is refused (413). So the app drops such files first and uploads in batches of at most 500 files and 48 MiB (`web/src/projects/upload.ts`). Unchanged files come back with `change: unchanged`. |
| Ingest progress | No push. Poll `GET /api/projects/{id}/documents` (`counts.{pending,indexing,ready,error}`) every 1 s while `pending + indexing > 0`, then stop. |
| CSV tables | `GET/POST /api/projects/{id}/tables`, `GET/DELETE …/tables/{name}` (first 20 rows) |
| Re-index | `POST /api/documents/{id}/reindex {full?}` (202), then poll as above |
| Document viewer, outline, chunk overlay | `GET /api/documents/{id}` (`DocumentDetail`: outline and chunks with their line ranges; add `?content=true` for the text) |
| Retrieval debugger | `POST /api/projects/{id}/search` (`SearchResult`: dense, sparse, fused and reranked ranks and scores, and timings). It takes about 4 s while reranking is on (M2.5 latency report), so show a processing state. |

### System, Settings, Runs (M3.3)

| Need | Call |
|---|---|
| Plan per tier, devices, engines, build | `GET /api/system` (also embeds `queue`, `live` and `context_mode`). Poll every 2 s, or use `/api/live` `stats.devices` for the fast-changing readings. |
| Restart an engine | `POST /api/system/engine/restart {role: llm\|aux, now?}` |
| Switch context mode | `POST /api/system/context-mode {mode, drafter?}`. It goes through the queue and can take seconds. |
| Settings | `GET /api/settings` · `PUT /api/settings` with any subset (`SettingsPatch`). The web search key is write-only: send `web_search.api_key` and read back `web_search.api_key_set`. |
| Prompt versions, diff, activate | `GET/POST /api/prompts`, `POST /api/prompts/{id}/activate`. The diff is computed in the app from the two `body` texts. |
| Evaluation | `GET /api/evals` (set, runner status, last 20 runs) · `POST /api/evals/runs` · `GET /api/evals/runs/{id}` (poll while running) · `POST /api/evals/runs/{id}/cancel` |
| Run list and filters | `GET /api/runs?chat_id=&kind=&limit=&offset=` |
| Run detail and token timeline | `GET /api/runs/{id}` + `GET /api/runs/{id}/frames` (section 6) |
| Replay | `POST /api/runs/{id}/replay`. It blocks until the replay finishes and returns `ReplayResult`. 409 means `not_replayable`, `mode_mismatch` or `cancelled`. |

### Dashboard (M3.4)

| View (spec 9.4) | Live | History |
|---|---|---|
| Routing grid | → `/api/live` `frame.experts`/`gates` | frames, or `GET /api/analytics/experts` |
| Expert graph | — | `GET /api/analytics/coactivation` |
| Loop view | `frame.loop_delta`, `resid_norm`, `router_entropy` | `GET /api/analytics/loop` |
| Token timeline | `frame.stage_ms`, `hop_ms`, `mtp` | frames |
| Throughput | `stats.tps` | `GET /api/analytics/throughput` |
| Memory | `stats.devices`, `frame.kv_rows`, `kv_host_blocks` | `GET /api/system` |

The analytics endpoints share the filters `run_id`, `chat_id`, `project_id`, `from`, `to`, `kind` and `limit`.

## 5. Streams

### Chat turn: `POST /api/chats/{id}/messages`

`EventSource` can only send GET, so **this stream is read with `fetch` and a `ReadableStream` parser.** The app's implementation is `readEvents()`/`sendMessage()` in `web/src/api/sse.ts`. Rules (details in `sse.md`):

1. Before the stream starts, a non-2xx answer is a JSON `Error` (409 `chat_busy`, 400, 404, 503).
2. Each frame is `event: <name>\ndata: <JSON>\n\n`. Skip `:` comment lines (a keep-alive every 15 s). Ignore event names you do not know.
3. The stream ends after exactly one `done` or `error`. Nothing resumes it. If the connection drops, refetch `GET /api/chats/{id}/messages`.
4. Aborting the fetch cancels the turn on the server within one token. So do not abort when the user leaves the chat view: keep the stream in a store (Zustand) that outlives the route, and abort only on an explicit cancel.
5. Build the turn in this order: `reasoning`/`token` texts are added to the current round. A `status round` starts a new round. `tool_call` adds a card (`valid: false` shows `raw`), and its `tool_result` (the same `id`) fills it in. `citation` adds a `Passage` to the turn's citation map, keyed by its `id` (`<doc>:<line>`, which is how the answer writes `[3:12]`).
6. `done.stop_reason`: `stop`, `length`, `context`, `cancelled` or `tool_limit`. Show every value except `stop` as a note under the answer. `done.citations` are the passages the final answer cites.
7. `error.code` `context_overflow` offers "start a new chat" or "switch to a larger context mode". With `engine_*` codes, the engine restarts by itself: watch `/api/health`. If `message_id` is set, a partial answer was stored with `status: error`.
8. Processing states that use the RGB motion (spec 9.2): `queue`, `waiting_for_engine`, `switching_mode`, `retrieving`, `summarising`, `prefill` and `tool`.

The order of events in a turn is in `sse.md` ("Order"). Note that in project chats, retrieval (round 0) comes **before** `queue`.

### Live feed: `GET /api/live`

A GET, so `EventSource` works. It sends `stats` on connect and then once a second, and `frame` at most `telemetry.live_fps` times a second. `skipped` counts the frames dropped since the previous one. The feed never ends. Open **one** shared connection for the whole app, and close it when no view uses it. 503 means telemetry is not running.

## 6. Binary run frames

`GET /api/runs/{id}/frames?start=&count=` (count ≤ 16384) answers `application/octet-stream` with the headers `X-Frame-Size`, `X-Frame-Start`, `X-Frame-Count`, `X-Frame-Total` and `X-Frame-Version`. The records have the Tier A layout of [`telemetry.md`](telemetry.md). Decode them in a Web Worker (spec 9.4), and pass the `ArrayBuffer` to the worker by transfer, not by copy. Check `X-Frame-Version` and refuse versions you do not know. Fetch long runs in ranges, using `X-Frame-Total`. A 404 with `no_trace` means the run has no trace file: show the run without a timeline.

## 7. Mock mode

`fixtures/` holds real recorded exchanges (see its README). `npm run dev:mock` in `web/` answers `/api` from them, with a Vite middleware (`web/mock/mockApi.ts`):

- the REST GETs from `fixtures/rest/*.json`;
- the chat stream by replaying `fixtures/sse/chat-*.sse` with the recorded pacing scaled down. The cancelled variant is for the cancel flow;
- `/api/live` by looping `fixtures/sse/live.sse`;
- frames from `fixtures/frames/run-adhoc-0-128.bin` with the headers in `index.json`.

The fixtures pass the contract checks, and `web/mock/mockApi.test.ts` checks every mock answer against `openapi.yaml` with the server's strictness, including the ones the mock makes itself (projects, new chats). So a screen that works in mock mode receives the same shapes from the real server. Routes the fixtures do not cover answer 503 `unavailable`. Ids, timings and text differ between recordings. Tests must not depend on them.

## 8. Not in the contract (the app handles these itself)

- **Ingest progress, eval progress and queue changes are not pushed.** The app polls them (section 4).
- **All of these are listed for the server as open item P3-c in `doli_plan.md`, to be sorted later.**
- **There is no search over chats or messages, and no ad hoc filter.** `GET /api/chats` filters only by `project_id`, so the app filters by title, and to ad hoc chats, within the pages it has loaded.
- **Stored messages carry no turn statistics** (TTFT, tok/s). The app shows them for turns that ended in the current session, and links every turn to its runs (`Message.run_id`) for the figures.
- **Prompt diff, chat titles from the first message, and grouping chats by date** are all done in the app.
- **Product name on the interface:** "Doli.cpp" (P3-b, decided 2026-12-11).
- **No detokenizer.** Run frames carry token ids only, so the token timeline shows ids. The run's stored answer is shown next to the timeline, but tokens cannot be aligned with it.
- **The built-in prompt texts are not exposed.** When no version of `persona`, `tools` or `summary` is active, the server uses text compiled into it, so the app can say "built-in in use" but cannot show or diff that text.
- **`GET /api/runs` has no total.** The Runs screen loads pages of 50 and offers "Load more" while a page comes back full.
- **WebGL library:** regl (P3-a, decided by the M3.4 spike).
- **Coactivation has no token-class filter.** The expert graph filters by layer visit and by the run filters only.
- **The run list has no prefill timing.** The Throughput view shows prompt tokens ÷ TTFT, a lower bound because TTFT includes queueing.
