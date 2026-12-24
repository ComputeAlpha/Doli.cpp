# Doli.cpp

An on-demand personal assistant that lives on one workstation (HPCMXD-AV12G-12T64) and helps with day-to-day tasks and data analysis over your own documents.

It runs fully locally. No cloud LLM is used; the only outbound call is the optional web search. It has three parts:

- **Inference engine** (`engine/`). Purpose-built for two models, split across an RTX 3080 Ti and a Titan V; the server serves one of them at a time:
  - **Inkling 2 Mini** (the default): 32K, 64K and 128K context modes.
  - **Qwen4 35B-A3B** (mixture of experts, 256 experts per layer): 64K, 256K and 1M context modes. Doli chats run in 256K, coding agents in 1M. The experts that do not fit on the GPUs run on the CPU.

  A second engine runs two small Qwen3 models on the CPU for embeddings and reranking.
- **Server** (`server/`, `doli-server`). A C++20 Drogon server with the HTTP API, an engine supervisor, project-scoped retrieval, an agent loop with tools, and the PostgreSQL + pgvector data layer. It also serves an OpenAI-compatible endpoint (`/v1/chat/completions`) for coding agents such as VS Code's.
- **Web app** (`web/`). React 19 and TypeScript, served by `doli-server`, with live WebGL analytics of the model.

| Measured, both cards | Inkling 2 Mini | Qwen4 35B-A3B |
|---|---|---|
| Decode | 77.6 tok/s at an empty context, 60–62 tok/s at 65K | 80.6 tok/s empty, 76.0 at 256K (llama.cpp on the same cards: 47.3), 64.5 at 1M |
| Prefill | 1,870–2,440 tok/s (llama.cpp: 190–540) | 1,334–1,477 tok/s up to 256K; a cold 250K-token prompt in 197 s |
| Telemetry overhead | +0.5% of decode time | |

The figures come from `docs/reports/m1.5-performance.md`, `docs/reports/phase1-bench.md` and `docs/reports/q4-performance.md` (Qwen4 without its drafter).

## Using it

Open **http://127.0.0.1:8420** once the server is running (see [Running](#running)).

| Screen | What it is for |
|---|---|
| **Chat** | Talk to Doli. In a project, answers cite the passages they use; click a citation to open it in the Library. Attach images and CSV tables. Web search runs when an API key is set. Answers stream and can be cancelled. Code blocks are syntax-colored and have a Copy button. |
| **Projects** | Create a project and drag a folder of Markdown/MDX files onto it. Doli chunks, embeds and indexes them, and shows the progress. You can also re-index the project or upload CSV tables. |
| **Library** | Browse a project's documents, rendered or as source, with an outline and an overlay of chunk boundaries. The retrieval debugger shows, for any query, what dense, sparse, fused and reranked search each return. |
| **Dashboard** | Live WebGL views of the model: expert routing, stage timings and memory tiers. Inkling adds its loop behaviour; Qwen4 adds where its experts were found (VRAM or CPU) and its sparse-attention statistics. The views can also replay a stored run. |
| **Runs** | Every generation, with its timings, a token timeline, per-token expert routing and a replay. Filter by model and by source: Doli's own chats, or coding-agent requests, grouped into sessions. |
| **System** | The served model, its context modes (with a switch) and caches; the VS Code entry to copy; GPU memory, temperature and power; engine state, with a restart button; the placement plan; disk use and run retention. |
| **Settings** | Server settings, the web search key, prompt versions, and evaluation runs. |

Inside a chat, Doli can call tools on its own: search and read the project's documents, `web_search` and `web_fetch`, and SQL over uploaded CSV tables (`table_query`).

Run records (the frames used for playback and replay, about 2 KB per generated token) are kept for 7 days. Deleting a chat also deletes its runs.

## Running

### One command: `./doli.sh`

```bash
./doli.sh              # build what changed (web app, engine, server), start, wait until ready, print the URL
./doli.sh status       # running? database and engines ready?
./doli.sh logs         # follow the server log
./doli.sh restart      # pick up a new build
./doli.sh down         # stop the server; it stops both engines and frees the GPUs
./doli.sh --service    # instead: install to /opt/doli and run as the systemd service (sudo)
```

Before starting, it checks the machine: the driver, CUDA 12.8, the toolchain, Node.js, PostgreSQL and the chosen model's files. Anything missing is reported with the `deploy/install.md` step that sets it up. It builds Drogon and creates the `doli` database when they are missing. It warns when a GPU lacks the roughly 10.5 GB Inkling needs, or, for Qwen4, when the machine has less than 64 GB of RAM.

Without `--service`, the server runs from the build tree in the background. Its log and pid are in `~/.local/state/doli/`. Other options: `--port N`, `--no-build`, `--test` (run the unit tests after the build).

### Choosing the model

```bash
deploy/fetch-models.sh qwen4          # once: about 36 GB, with 33 GB more free while its shards merge
./doli.sh --model qwen4               # serve Qwen4 35B-A3B; remembered for later up and restart
./doli.sh restart --model inkling     # back to Inkling 2 Mini
./doli.sh status                      # shows the served model and the engine's mode
```

`deploy/fetch-models.sh inkling|qwen4|all` fetches only the named model's files, plus the retrieval models. It checks each file's size, skips what is already there, and merges Qwen4's three shards into one file (`deploy/gguf-merge.py`, no llama.cpp needed). `--check` lists what is missing without fetching anything.

Settings (sampling, context mode, reasoning effort, the agents' defaults) are kept per model, so switching models keeps each one's own. Chats, projects and runs are shared; a run records the model that wrote it.

With `--service`, `--model` is written into `/etc/doli/server.json` (`"model"`). For a build-tree server started by hand, pass `--model qwen4-35b-a3b`.

### Installed (recommended for daily use)

[`deploy/install.md`](deploy/install.md) takes a clean Ubuntu 24.04 machine to a running service. It was checked end to end by `deploy/check-install.sh`. `./doli.sh --service` does the build, install and service steps for you. By hand:

```bash
deploy/build-drogon.sh                                     # Drogon 1.9 into ~/.local/opt/doli-deps
(cd web && npm ci && npm run build)                        # the web app, before the install
cmake --preset release && cmake --build --preset release
sudo cmake --install build/release --prefix /opt/doli
/opt/doli/bin/doli-server --migrate-only                   # after the database setup in install.md step 9
sudo cp /opt/doli/share/doli/deploy/doli-server@.service /etc/systemd/system/
sudo systemctl daemon-reload && sudo systemctl enable --now "doli-server@$USER"
```

Before the install, fetch the model files: `deploy/fetch-models.sh inkling` (or `qwen4`, or `all`; install.md step 10). To serve Qwen4, set `"model": "qwen4-35b-a3b"` in `/etc/doli/server.json` (step 11).

`doli-server` starts and supervises both engines itself. The LLM engine takes about a minute to load. `curl -s http://127.0.0.1:8420/api/health` reports `"status": "ok"` once everything is ready.

### From the build tree (development)

The server finds `doli-engine` next to itself and serves `web/dist`, so no configuration is needed:

```bash
(cd web && npm run build)
./build/release/bin/doli-server                  # http://127.0.0.1:8420, database "doli"
./build/release/bin/doli-server --print-config   # the effective configuration
```

Useful flags:

| Flag | Effect |
|---|---|
| `--model PROFILE` | Serve `inkling-2-mini` or `qwen4-35b-a3b` |
| `--port N` | Listen on another port |
| `--db CONNINFO` | Use another database |
| `--config FILE` | Read a configuration file (see `deploy/doli-server.example.json`) |
| `--no-llm`, `--no-aux`, `--no-engines` | Start without one or both engines |
| `--log-level LEVEL` | Set the log level |

When run from the build tree, the run records go to `~/.local/state/doli/runs`. The configuration keys are described in `server/config/config.h` and `docs/contracts/frontend.md`.

### Coding agent in VS Code

Doli serves an OpenAI-compatible endpoint at `http://127.0.0.1:8420/v1/chat/completions`, with streaming, tool calls and images. No API key is checked. VS Code's agent mode uses it through a Custom Endpoint provider. Qwen4 is the agent model: an agent request switches it to its 1M mode, and Doli chats keep their 256K default.

1. Open **System** in Doli, then the **VS Code entry** under the model, and copy it.
2. In VS Code, run **Chat: Manage Language Models**, choose **Add Models** → **Custom Endpoint**, and give the group a name (say `Doli`), any API key (none is checked) and the API type **Chat Completions**. VS Code opens `chatLanguageModels.json` with the new group:

   ```json
   [
     {
       "name": "Doli",
       "vendor": "customendpoint",
       "apiKey": "doli",
       "models": [
         { "id": "qwen4-35b-a3b", "name": "Doli Qwen4 35B-A3B",
           "url": "http://127.0.0.1:8420/v1/chat/completions", "apiType": "chat-completions",
           "streaming": true, "toolCalling": true, "vision": true, "thinking": true,
           "contextWindow": 1048576, "maxInputTokens": 1015808, "maxOutputTokens": 32768,
           "supportsReasoningEffort": ["high", "off", "low", "xhigh"],
           "reasoningEffortFormat": "chat-completions", "editTools": ["find-replace"] }
       ]
     }
   ]
   ```

   Paste the copied entry into the group's `models` list and save. The System page shows the entry for the model and port actually served.
3. Pick **Doli Qwen4 35B-A3B** in the chat's model picker (restart VS Code if it does not show) and switch the chat to **Agent**. The reasoning effort starts at `high` (the agent setting `api.reasoning_effort`); the picker offers `off`, `low` and `xhigh`.

Notes:
- **Mode switch.** The first agent request switches the engine up to the agents' mode, which takes 5–15 s once. VS Code's requests and Doli's chats share the one engine and wait for each other.
- **Speed.** The first request of a session prefills VS Code's whole prompt (its tools and instructions, about 40K tokens), which takes close to a minute. Later rounds reuse the held conversation (96–99% of the prompt) and start in about a second. A new effort, or a tool list that grows as VS Code's extensions start, changes the start of the prompt and causes one more full prefill.
- **Defaults** for agents are in **Settings**, group *Agents (OpenAI API)*, per model: the context mode (Qwen4 `1m`, Inkling `128k`), the reasoning effort (Qwen4 `high`, Inkling `medium`) and the output limit (Qwen4 32,768 tokens).
- **Runs.** Every agent request is recorded as a run. **Runs → Source: Agents (API)** lists them, grouped into sessions with their rounds, reuse and reasoning tokens.
- **From another machine**, forward the port (`ssh -L 8420:127.0.0.1:8420 <host>`) and keep the `127.0.0.1` url.
- Other OpenAI-compatible clients work too: `GET /v1/models` lists the served model. The details are in [`docs/contracts/openai.md`](docs/contracts/openai.md).

### Web app development

```bash
cd web
npm ci
npm run dev:mock     # http://127.0.0.1:5173, answered from recorded fixtures (no GPU, no server)
npm run dev          # http://127.0.0.1:5173, /api proxied to doli-server on :8420
```

See [`web/README.md`](web/README.md).

### Stopping

- **Service:** `sudo systemctl stop "doli-server@$USER"`.
- **Foreground:** Ctrl+C.
- **Background:** `kill <pid>`.

On SIGTERM the server stops both engines and frees the GPUs.

The server listens on 127.0.0.1 only. To use it from another machine, forward the port: `ssh -L 8420:127.0.0.1:8420 <host>`.

## Requirements

| | |
|---|---|
| OS | Ubuntu 24.04 LTS |
| CPU | AVX-512 (built for Zen 4/5) |
| GPUs | RTX 3080 Ti (sm_86) and Titan V (sm_70), driver branch 580. Either card alone also works, and so does the CPU alone, more slowly |
| Toolchain | GCC 13, CMake 3.28+, Ninja, CUDA 12.8, Node.js 22 (web build only) |
| Libraries | Drogon 1.9 (built by `deploy/build-drogon.sh`), GoogleTest, spdlog, libpq, libcurl, cmark-gfm |
| Database | PostgreSQL 16 with pgvector 0.8+ (`deploy/postgres.md`) |
| RAM | 32 GB for Inkling 2 Mini; 64 GB for Qwen4 35B-A3B, whose experts that do not fit on the GPUs stay in RAM |
| Models | In `~/models`, fetched by `deploy/fetch-models.sh` (`deploy/models.md`). Inkling 2 Mini: about 19 GB (Q4_K_M, the DSpark drafter, the vision projector). Qwen4 35B-A3B: about 36 GB (Q4_K_M, the MTP drafter, the vision projector). Both include the Qwen3 embedding and reranker 0.6B |

The exact versions are pinned in [`deploy/toolchain.md`](deploy/toolchain.md).

## Build

```bash
cmake --preset release            # or: debug, relwithdebinfo, cpu-only, asan
cmake --build --preset release
```

The engine tools are useful on their own:

```bash
M=~/models/inkling-2-mini/Inkling-2-Mini-UD-Q4_K_M.gguf
./build/release/bin/doli-info                      # build info, CPU features, GPUs, per-card smoke kernel
./build/release/bin/doli-inventory $M
./build/release/bin/doli-validate  $M --backend dual --mode 64k   # against the CPU reference / llama.cpp
./build/release/bin/doli-calibrate $M --kv q8_0                    # per-device cost table
./build/release/bin/doli-bench     $M --mode 64k --fill 0,32768,65000
./build/release/bin/doli-spec      $M --mode 64k                   # drafter on/off per prompt
./build/release/bin/doli-run       $M --prompt "Hi" --out runs/hi
./build/release/bin/doli-replay    $M runs/hi --tierc

Q=~/models/qwen4/Qwen4-35B-A3B-Q4_K_M.gguf          # the same tools take Qwen4's file
./build/release/bin/doli-bench     $Q --mode 256k --fill 0,131072,262000
```

## Tests

Every CTest test has a label:
- `unit`: needs no hardware.
- `cpu-model`: needs the GGUF files under `~/models`, or `DOLI_MODEL_DIR`.
- `gpu`: needs the GPUs.
- `db`: needs a throw-away PostgreSQL database; setup in `deploy/postgres.md`.
- `bench`: benchmarks.

```bash
ctest --preset unit               # no hardware needed
ctest --preset db                 # needs PostgreSQL + pgvector
ctest --preset cpu-model          # reads the model files
ctest --preset gpu                # needs the GPUs (stop doli-server first)
ctest --preset all                # everything except benchmarks
ctest --preset asan               # after: cmake --preset asan && cmake --build --preset asan

cd web
npm run check                     # types from openapi.yaml, tsc, Vitest
npm run e2e                       # Playwright flows in mock mode
npm run e2e:server                # the same flows against a running doli-server
```

## Documentation

| | |
|---|---|
| [`docs/doli_spec.md`](docs/doli_spec.md) | Specification |
| [`docs/doli_plan.md`](docs/doli_plan.md) | Delivery plan, milestone status and decisions |
| [`docs/qwen4_spec.md`](docs/qwen4_spec.md) | The Qwen4 addendum: the second model, one-card and CPU configurations, the agent endpoint |
| `docs/reports/` | One report per milestone (M1.0–M3.5, H0–H1, Q0–Q7, V0, U0), with measurements |
| `docs/contracts/` | Frozen wire formats: `openapi.yaml`, `openai.md` (the `/v1` endpoint), `sse.md`, `ipc.md`, `telemetry.md`, `frontend.md`, recorded fixtures for both models |
| `deploy/` | Install guide and checker, model fetching (`fetch-models.sh`, `gguf-merge.py`), toolchain pin, models, PostgreSQL, the systemd unit |

llama.cpp build 12779 is the correctness and speed reference. The scripts are in `bench/oracle/`, the method in `docs/reports/m1.0-foundation.md` and `m1.1-cpu-reference.md`, and the per-device cost tables in `bench/calibration/`.

## Layout

```
engine/        inference engine (Phase 1)
  common/      build info, logging, JSON
  backend/     cpu (AVX-512), cuda (sm_70 + sm_86)
  kv/          KV cache layout (per-evaluation caches, local rings, FP16 / 8-bit)
  placement/   planner: device budgets, tiers T0-T3, plan JSON
  mtp/         DSpark drafter and the draft-and-verify loop
  telemetry/   token frames, trace files, shared-memory ring
  runtime/     generation loop, run records, deterministic replay
  gguf/ tokenizer/ sampler/ tensor/ vision/ ipc/
  graph/       inkling2_loop and qwen4: CPU references, CUDA forward passes, dual-GPU engines
  tools/       doli-engine and the tools above
server/        doli-server (Phase 2)
  api/         HTTP endpoints, SSE, static web app
  supervisor/  engine processes, restart policy, IPC client
  gen/ agent/ chat/   chat turns, agent loop and tools
  rag/         chunking, ingest, hybrid retrieval, reranking
  store/ db/ migrations/   PostgreSQL data layer, retention
  eval/        evaluation runs
web/           web app (Phase 3): React, TypeScript, Vite, regl
deploy/        install guide and checker, model fetching, systemd unit, toolchain, models, PostgreSQL
bench/         llama.cpp oracle scripts, calibration tables
eval/          prompt sets, tokenizer strings, captured oracle outputs, evaluation documents
docs/          spec, plan, milestone reports, contracts
```

## Status

- **Phase 1 (engine)** and **Phase 2 (server)** are complete.
- **Phase 3 (web app)** is on branch `phase-3/frontend`, with M3.0–M3.5 done.
- **The Qwen4 addendum** (`docs/qwen4_spec.md`) is on branch `engine-build/qwen4`, built on Phase 3. It adds the second model, one-card and CPU configurations, the VS Code agent endpoint, and the interface and deployment for both models. The install check passed on it for both models (2026-12-24).
- Left before the merge: an 8-hour soak (`web/soak/run.sh`, e.g. `DOLI_SOAK_MODEL=qwen4-35b-a3b web/soak/run.sh OUT 8`), run when the GPUs can stand idle.

See [`docs/doli_plan.md`](docs/doli_plan.md) for details.
