# U0 report: Qwen4 in the interface, and deployment

Branch `engine-build/qwen4`, 2026-12-24, on top of V0 (`44ad6a0`). Spec: `docs/qwen4_spec.md` section 11 (server and interface), 9.3 (agents) and the U0 row of section 14. Nothing is committed; the changes are in the working tree for review.

U0 finishes the interface work V0 left open and brings the deployment scripts up to the two-model server. The 8-hour soak is the one check left: it runs when the GPUs can be left idle for it.

## Exit criteria

| Criterion | Result |
|---|---|
| Agent sessions in the interface | **Met.** Requests over `/v1` are grouped into sessions (migration 0008). The Runs page filters by source and session. A run shows its session, round and reasoning tokens. Against the real Qwen4 server, a 6-round scripted agent task was recorded as one session, rounds 1–6. |
| The engine's mode when an agent switched it | **Met.** The System page says when the engine runs in the agents' mode while new chats default to another. A chat shows `engine 1m` next to its own mode. |
| Real Qwen4 fixtures | **Met.** `test_fixtures_qwen4` records the Qwen4 set from the real engines into `docs/contracts/fixtures/qwen4/` (0.8 MB). The mock's Qwen4 mode now serves the real status, placement plan, analytics, aggregates and telemetry frames, and synthesises only the rest. |
| Typed schemas | **Met.** openapi 1.2.0 types the model's capabilities, layout and image geometry, the stage plan and the Qwen4 loop statistics. The web app uses them in place of its local copies. |
| Web interface against the real server, Qwen4 in `1m`, after an agent session | **Met.** 29 flows pass and 16 skip (mock-only, or they would change your setup). One flow was Inkling-specific and now follows the served model (Findings 4). |
| Deployment scripts | **Met.** `deploy/fetch-models.sh` fetches one model's files on demand. `deploy/gguf-merge.py` merges Qwen4's shards without llama.cpp. The install guide covers choosing the model, and the install check covers both models and `/v1`. |
| Install check rerun (deferred since 2026-12-12) | **Met.** `deploy/check-install.sh` passed in a fresh Ubuntu 24.04 container on both cards. Every block of the guide ran, and the unit tests passed there (206/206). The server then answered a chat turn and a two-round agent session under Inkling, then the same under Qwen4. |
| Soak harness ready | **Met.** `web/soak/soak.mjs` follows the served model's modes and layout and adds a `/v1` agent session every 40 minutes. `DOLI_SOAK_MODEL` picks the model. A 12-minute smoke under Qwen4 ran 101 actions with no failures (below). The 8-hour run itself is left for when the GPUs can stand idle. |
| Regressions | **Met.** Non-GPU tests 357/357. GPU chat-turn, latency and RAG tests 16/16 under both models. Web: unit tests 134/134, mock e2e 45/45. |

## What was built

### Agent sessions (server)

- **Migration 0008** adds `runs.session_of`: for an `api` run, the id of the first run of the agent conversation.
- **Linking.** The server links a request to the earlier answer it carries. The key is the same one the reasoning memory uses: the first tool call's id, or the answer text. The newest such message wins. The link lives in memory for the last 1,024 answers, so after a restart a continuing conversation starts a new session.
- **Fields.** `round` counts the request's assistant messages, plus one. `timings.reasoning_tokens` records the output tokens in the reasoning channel.
- **API.** `GET /api/runs` takes `source` and `session_of`, and lists `session_of`, `round` and `reasoning_tokens`. `GET /api/runs/{id}` adds `session_runs`.
- **The VS Code entry** lists `api.reasoning_effort` first in `supportsReasoningEffort` (V0 decision 1, `high` for Qwen4). VS Code sends the first value until the user picks one.

### Interface (web)

- **Runs page.**
  - The Source filter offers all, Doli, or agents (API).
  - The Model filter now runs on the server; before, it filtered only the pages already loaded.
  - The Chat / session column links an `api` run to its session's list (`#125 · r3`).
  - The Output column shows reasoning tokens.
- **Run detail.**
  - The prompt tile shows the reused share.
  - The output tile shows reasoning tokens.
  - The facts list the agent session, round and session size.
- **System page.** A note appears when the engine runs in the agents' mode while chats default to another mode. Qwen4's stage plan shows from the schema type.
- **Chat.** `engine 1m` appears next to a chat's mode when the engine holds a larger one.
- **Typed schemas.** `LoopTiers`, `LoopQsa`, `StagePlan`, `ModelCapabilities`, `ModelLayout` and `ImageGeometry` replace the web's local types.
- **Mock.**
  - Its Qwen4 mode reads `fixtures/qwen4`: status after the turns, plan, analytics, run aggregates and frames.
  - It gained a minimal `POST /v1/chat/completions` that switches up like the server.
  - It seeds a three-request agent session.
  - Its model layout now has the engine's shape (Findings 3).

### Fixtures

`test_fixtures_engine.cpp` is built twice. The Inkling build writes as before. The Qwen4 build (`test_fixtures_qwen4`) writes under `fixtures/qwen4/`. Both builds now also record:
- `system-after.json`: the engine's status after the turns, with drafter and cache statistics;
- an agent session over `/v1`: `sse/v1-chat-completions.sse`, `rest/v1-chat-completion.json` and `rest/runs-api.json`. The test asserts that the two requests form one session and that the second reuses the first's prompt.

The committed Qwen4 set has real values: draft acceptance 73% over 551 rounds, 2 snapshots and 2 parked sessions, the stage plan (Titan V layers 0–15, 3080 Ti 16–39 and the head, 3,074 experts on the CPU, 92.8% of expert evaluations from VRAM), and 220 frames of version 2.

### Deployment

- **`deploy/fetch-models.sh inkling|qwen4|all`** fetches only what is named, plus the retrieval models.
  - It checks every file's size and keeps files already present.
  - It renames Unsloth's `Mainline_Support/*.gguf_file`.
  - It merges Qwen4's three shards and then deletes them.
  - `--check` lists what is missing and exits 1.
  - Tested against `~/models` (all present). One real download (the 504 MB Inkling drafter, into the scratchpad) ran the download, rename and cleanup path, and the second run kept the file.
- **`deploy/gguf-merge.py`** is a standard-library version of `llama-gguf-split --merge`, so a fresh install needs no llama.cpp. Its output is byte-identical to llama.cpp's merge: I checked by splitting the Q4_0 MTP file into 4 shards and merging them both ways. Its tensors and metadata match the original file, and `doli-inventory` reads it.
- **`deploy/install.md`:**
  - RAM and disk per model;
  - step 10 compares the two models and uses the fetch script, plus `--check`;
  - step 11 says how to choose the model (`"model"`, or `--model` for one run);
  - "Upgrading" points to `--check`.
- **`deploy/models.md`** points to the scripts.
- **`deploy/check-install.sh`:**
  - It now checks one chat turn, `/v1/models`, a streamed `/v1` request and a two-round agent session per model: Inkling, then Qwen4 when `~/models` has it.
  - It pins `--platform linux/amd64` (Findings 5).
  - It installs `procps` and stops the guide's server by name between the two models.

## Measurements

### Install check (fresh container, both cards)

The CUDA packages came from the check's apt cache, and the models were in the page cache, so the run took a few minutes rather than the documented 30–60.

| Step | Result |
|---|---|
| Guide blocks (packages, CUDA 12.8, Node 22, Drogon, build for sm_70 and sm_86, install, PostgreSQL, models check, configuration) | all ran |
| `ctest --preset unit` in the container | 206/206 |
| Inkling 2 Mini: chat turn, `/v1/models`, streamed `/v1`, two-round agent session | pass; round 2 reused 60 tokens |
| Qwen4 35B-A3B (`--model`): the same | pass; round 2 reused 41 tokens |

### The real-server pass (Qwen4, scratch server, scratch database)

1. A scripted agent task (`agent_replay.py --task fix`) switched the engine to `1m` and passed in 6 rounds. Every round after the first reused 92–98% of its prompt, with 0.3–0.9 s to the first token.
2. The web flows then ran against that server: 29 pass, 16 skip.
3. Every chat turn of the pass ran in `1m` while new chats still defaulted to `256k`, as decided in V0 (decision 3).
4. The server logged no errors. Migration 0008 applied to the scratch database in 16 ms.

### Soak harness

The soak now reads the served model from `/api/system`:
- It switches between the model's two smallest modes every 25 minutes (Qwen4 `64k` ↔ `256k`).
- It runs a turn in the largest mode every 2 hours (Qwen4 `1m`).
- It queries coactivation on a layer the model has.
- Every 40 minutes it runs an agent session over `/v1`: a `read_file` tool, the client answering each call with a repository document, four rounds. The engine then returns to the chats' mode, as when a user comes back from VS Code.

`run.sh` passes `DOLI_SOAK_MODEL` as `--model`.

The 12-minute Qwen4 smoke on its own database:
- **Actions:** 101 (29 UI turns, 20 project turns, 10 ad-hoc, 6 cancelled, 4 image, 8 replays, 6 document uploads, 10 read sweeps, 8 browse rounds, 1 agent session), all OK.
- **Engines:** one start each.
- **The agent session:** four rounds in `1m`, one session (`session_of` 81, rounds 1–4). Each round reused all of the previous round's prompt and answer (247 of 248, 2,545 of 2,559, 3,070 of 3,089).
- **Output cap.** Its answers hit the 512-token cap at effort `high`, so the cap is now 2,048.

The smoke is too short for leak slopes. The server's memory stayed at 66–75 MiB RSS.

## Findings

1. **The OpenAPI file had `off` unquoted in the `Effort` enum.** Python's YAML reader takes a bare `off` as `false`, so the contract checker rejected Qwen4's real `off` effort. The TypeScript generator reads it as a string, so the web app never noticed. The Qwen4 fixture recording caught it. Now quoted.
2. **`X-Frame-Version` was always 1.** The server sent `1` for every run, while Qwen4's frames are version 2 and the mock sent 2. The web app reads each frame's own version, so nothing broke. The header now carries the frames' own version.
3. **The mock's model layout did not match the engine's.** `attention_layers` was a count rather than a list of layers, the loop used `first`/`last` rather than `start`/`end`, and the Qwen4 stages were bare pairs rather than objects. The new schemas caught it. The mock now has the engine's shape.
4. **One web flow assumed Inkling.** The settings flow picked KV precision `q8_0`, which Qwen4 does not offer, and timed out against a real Qwen4 server. It now picks another value the served model offers, or skips that step.
5. **The local `ubuntu:24.04` image had broken metadata.** It had no architecture and was dated 1970, so the first install check started under arm64 emulation. I stopped it and pinned the check to `linux/amd64`, which also pulls the right image.
6. **The 0007 migration test popped "the last migration".** With 0008 present, that was no longer 0007, so the test now removes every migration from 0007 on.
7. **Sessions are linked in memory.** After a server restart, a conversation that continues starts a new session (Decision 3).

## Decisions for you

1. **Commit the Qwen4 fixture set** (`docs/contracts/fixtures/qwen4/`, 0.8 MB, re-recorded on this tree). *Recommended:* commit it. The mock's Qwen4 mode and its e2e flows now rely on it.
2. **Refresh the committed Inkling set.** It predates openapi 1.1.0, so it has no model fields, no `/v1` session and no `system-after.json`. The mock patches the gaps in. A refresh (`DOLI_FIXTURES_DIR=docs/contracts/fixtures ctest -R '^Fixtures'`, 1 minute on the GPUs) would replace it with this build's output. *Recommended:* refresh it now, while the e2e flows are fresh in mind. It may shift a few mock values that the flows check.
3. **Session links survive restarts?** They live in memory, which is enough for one VS Code session at a time. Keeping them across restarts would need the keys stored in the database (a small table, written every request). *Recommended:* leave them in memory.
4. **The example configuration's model.** `deploy/doli-server.example.json` serves Inkling 2 Mini, the smaller model, which needs no 64 GB of RAM. *Recommended:* keep Inkling as the example's default; the guide now shows how to switch. If this machine should come up on Qwen4, set `"model"` in its own `/etc/doli/server.json`.

## GPU regression tests

`ctest -L gpu -R 'EngineTurn|Latency|RagEndToEnd' -j1` on this tree: 16/16 pass. That covers the chat-turn suites under both models (reuse, cancel, engine kill and CUDA fault recovery, aggregates and replay, native tool calls, summaries), the retrieval latency test and RAG end to end. Both fixture recordings pass with the new `/v1` session checks: Inkling (into the build directory) and Qwen4 (into `docs/contracts/fixtures/qwen4`).

## Housekeeping

- **Scratch database.** `doli_q7_e2e` (the real-server web pass, now at migration 0008) is still there for a look; drop it with `dropdb doli_q7_e2e` when you are done. The soak smoke's database is dropped. Your `doli` database was not touched.
- **Scratch files.** The test shards and merges from the gguf-merge check (about 4 GB) are removed.
