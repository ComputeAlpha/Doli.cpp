# Doli.cpp

An on-demand personal assistant that lives on one workstation (HPCMXD-AV12G-12T64) and helps with day-to-day tasks and data analysis over your own documents.

It runs fully locally. No cloud LLM is used; the only outbound call is the optional web search. It has three parts:

- **Inference engine** (`engine/`). Purpose-built for Inkling 2 Mini, split across an RTX 3080 Ti and a Titan V, with a 64K context and a 128K mode on demand. A second engine runs two small Qwen3 models on the CPU for embeddings and reranking.
- **Server** (`server/`, `doli-server`). A C++20 Drogon server with the HTTP API, an engine supervisor, project-scoped retrieval, an agent loop with tools, and the PostgreSQL + pgvector data layer.
- **Web app** (`web/`). React 19 and TypeScript, served by `doli-server`, with live WebGL analytics of the model.

| Measured (Phase 1 gate) | |
|---|---|
| Decode | 77.6 tok/s at an empty context, 60–62 tok/s at 65K |
| Prefill | 1,870–2,440 tok/s (llama.cpp on the same cards: 190–540) |
| Telemetry overhead | +0.5% of decode time |

The figures come from `docs/reports/m1.5-performance.md` and `docs/reports/phase1-bench.md`.

## Using it

Open **http://127.0.0.1:8420** once the server is running (see [Running](#running)).

| Screen | What it is for |
|---|---|
| **Chat** | Talk to Doli. In a project, answers cite the passages they use; click a citation to open it in the Library. Attach images and CSV tables. Web search runs when an API key is set. Answers stream and can be cancelled. Code blocks are syntax-colored and have a Copy button. |
| **Projects** | Create a project and drag a folder of Markdown/MDX files onto it. Doli chunks, embeds and indexes them, and shows the progress. You can also re-index the project or upload CSV tables. |
| **Library** | Browse a project's documents, rendered or as source, with an outline and an overlay of chunk boundaries. The retrieval debugger shows, for any query, what dense, sparse, fused and reranked search each return. |
| **Dashboard** | Live WebGL views of the model: expert routing, loop behaviour, stage timings and memory tiers. The views can also replay a stored run. |
| **Runs** | Every generation, with its timings, a token timeline, per-token expert routing and a replay. |
| **System** | GPU memory, temperature and power; engine state, with a restart button; the context mode (64K / 128K); the placement plan; disk use and run retention. |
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

Before starting, it checks the machine: the driver, CUDA 12.8, the toolchain, Node.js, PostgreSQL and the model files. Anything missing is reported with the `deploy/install.md` step that sets it up. It builds Drogon and creates the `doli` database when they are missing, and warns when a GPU lacks the roughly 10.5 GB the engines need.

Without `--service`, the server runs from the build tree in the background. Its log and pid are in `~/.local/state/doli/`. Other options: `--port N`, `--no-build`, `--test` (run the unit tests after the build).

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
| `--port N` | Listen on another port |
| `--db CONNINFO` | Use another database |
| `--config FILE` | Read a configuration file (see `deploy/doli-server.example.json`) |
| `--no-llm`, `--no-aux`, `--no-engines` | Start without one or both engines |
| `--log-level LEVEL` | Set the log level |

When run from the build tree, the run records go to `~/.local/state/doli/runs`. The configuration keys are described in `server/config/config.h` and `docs/contracts/frontend.md`.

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
| GPUs | RTX 3080 Ti (sm_86) and Titan V (sm_70), driver branch 580 |
| Toolchain | GCC 13, CMake 3.28+, Ninja, CUDA 12.8, Node.js 22 (web build only) |
| Libraries | Drogon 1.9 (built by `deploy/build-drogon.sh`), GoogleTest, spdlog, libpq, libcurl, cmark-gfm |
| Database | PostgreSQL 16 with pgvector 0.8+ (`deploy/postgres.md`) |
| Models | About 19 GB in `~/models`: Inkling 2 Mini Q4_K_M, its DSpark drafter and vision projector, Qwen3 embedding and reranker 0.6B (`deploy/models.md`) |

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
| `docs/reports/` | One report per milestone (M1.0–M3.5), with measurements |
| `docs/contracts/` | Frozen wire formats: `openapi.yaml`, `sse.md`, `ipc.md`, `telemetry.md`, `frontend.md`, recorded fixtures |
| `deploy/` | Install guide, toolchain pin, models, PostgreSQL, the systemd unit |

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
  graph/       inkling2_loop: CPU reference, CUDA forward pass, dual-GPU engine
  tools/       doli-engine and the tools above
server/        doli-server (Phase 2)
  api/         HTTP endpoints, SSE, static web app
  supervisor/  engine processes, restart policy, IPC client
  gen/ agent/ chat/   chat turns, agent loop and tools
  rag/         chunking, ingest, hybrid retrieval, reranking
  store/ db/ migrations/   PostgreSQL data layer, retention
  eval/        evaluation runs
web/           web app (Phase 3): React, TypeScript, Vite, regl
deploy/        install guide and checker, systemd unit, toolchain, models, PostgreSQL
bench/         llama.cpp oracle scripts, calibration tables
eval/          prompt sets, tokenizer strings, captured oracle outputs, evaluation documents
docs/          spec, plan, milestone reports, contracts
```

## Status

- **Phase 1 (engine)** and **Phase 2 (server)** are complete.
- **Phase 3 (web app)** is on branch `phase-3/frontend`, with M3.0–M3.5 done.
- Before Phase 3 merges, the next iteration adds a second model option; then an 8-hour soak and an install check run on the final tree.

See [`docs/doli_plan.md`](docs/doli_plan.md) for details.
