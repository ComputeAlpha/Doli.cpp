# Doli.ai

An on-demand personal assistant that lives within the system (HPCMXD-AV12G-12T64) to help with day-to-day tasks and data analysis.

Fully local: a purpose-built inference engine for Inkling 2 Mini across an RTX 3080 Ti and a Titan V, a C++ backend with project-scoped retrieval, and a web interface.

- Specification: [`docs/doli_spec.md`](docs/doli_spec.md)
- Delivery plan: [`docs/doli_plan.md`](docs/doli_plan.md)
- Toolchain pin: [`deploy/toolchain.md`](deploy/toolchain.md)
- Model files by phase: [`deploy/models.md`](deploy/models.md)

## Build

Requires Ubuntu 24.04, GCC 13, CMake 3.28+, Ninja, CUDA 12.8 (driver branch 580), GoogleTest and spdlog. See `deploy/toolchain.md`.

```bash
cmake --preset release            # or: debug, relwithdebinfo, cpu-only
cmake --build --preset release
./build/release/bin/doli-info     # build info, CPU features, GPUs, per-card smoke kernel
./build/release/bin/doli-inventory ~/models/inkling-2-mini/Inkling-2-Mini-UD-Q4_K_M.gguf
./build/release/bin/doli-validate  ~/models/inkling-2-mini/Inkling-2-Mini-UD-Q4_K_M.gguf   # CPU reference vs llama.cpp
./build/release/bin/doli-validate  ~/models/inkling-2-mini/Inkling-2-Mini-UD-Q4_K_M.gguf --backend cuda --device 0
./build/release/bin/doli-calibrate ~/models/inkling-2-mini/Inkling-2-Mini-UD-Q4_K_M.gguf --kv q8_0   # per-device cost table
./build/release/bin/doli-validate  ~/models/inkling-2-mini/Inkling-2-Mini-UD-Q4_K_M.gguf --backend dual --mode 64k
./build/release/bin/doli-bench     ~/models/inkling-2-mini/Inkling-2-Mini-UD-Q4_K_M.gguf --mode 64k --fill 0,32768,65000
./build/release/bin/doli-spec      ~/models/inkling-2-mini/Inkling-2-Mini-UD-Q4_K_M.gguf --mode 64k   # drafter on/off per prompt
./build/release/bin/doli-run       ~/models/inkling-2-mini/Inkling-2-Mini-UD-Q4_K_M.gguf --prompt "Hi" --out runs/hi
./build/release/bin/doli-replay    ~/models/inkling-2-mini/Inkling-2-Mini-UD-Q4_K_M.gguf runs/hi --tierc
```

## Tests

Every test has a label: `unit` (no hardware), `cpu-model` (needs GGUF files under `~/models`, or `DOLI_MODEL_DIR`), `gpu`, `bench`, `db` (a throw-away PostgreSQL database; setup in `deploy/postgres.md`).

```bash
ctest --preset unit               # no hardware needed
ctest --preset gpu                # needs the GPUs
ctest --preset cpu-model          # reads the model files
ctest --preset db                 # needs PostgreSQL + pgvector (deploy/postgres.md)
ctest --preset all                # everything except benchmarks
ctest --preset asan               # after: cmake --preset asan && cmake --build --preset asan
```

## Reference oracle

llama.cpp build 12779 serves as the correctness and speed reference. See:

- `bench/oracle/` and `docs/reports/m1.0-foundation.md`;
- `docs/reports/m1.1-cpu-reference.md`, for how the CPU reference is validated against it;
- `docs/reports/m1.2-cuda-single-device.md`, for the CUDA engine on each card;
- `docs/reports/m1.3-dual-gpu.md`, for the two-GPU engine;
- `docs/reports/m1.4-telemetry-mtp.md`, for telemetry, replay and speculative decoding.

Per-device cost tables are in `bench/calibration/`.

## Layout

```
engine/        inference engine (Phase 1)
  common/      build info, logging, JSON
  backend/     cpu (AVX-512), cuda (sm_70 + sm_86)
  kv/          KV cache layout (per-evaluation caches, local rings, FP16 / 8-bit)
  placement/   planner: device budgets, tiers T0-T3, plan JSON
  mtp/         DSpark drafter (CPU reference, CUDA) and the draft-and-verify loop
  telemetry/   token frames, trace files, shared-memory ring
  runtime/     generation loop, run records, deterministic replay
  sampler/ tensor/ vision/ ipc/
  gguf/        GGUF loader
  tokenizer/   byte-level BPE and the Inkling chat format
  graph/       inkling2_loop: model binding, CPU reference, CUDA forward pass, dual-GPU engine
  tools/       doli-info, doli-inventory, doli-validate, doli-calibrate, doli-bench,
               doli-spec, doli-run, doli-replay
  tests/
cmake/         build helpers (doli_add_module, doli_add_tool, doli_add_test)
bench/oracle/  llama.cpp reference server, capture and compare scripts
bench/calibration/  per-device cost tables from doli-calibrate
eval/          engine prompt set, tokenizer strings, captured oracle outputs (GPU and CPU llama.cpp)
deploy/        toolchain pin, model files by phase; later systemd units
docs/          spec, plan, inventory, milestone reports, contracts (wire formats)
```

`server/` (Phase 2): `doli-server`, the HTTP API, engine supervisor and data layer; see `deploy/postgres.md` and `deploy/systemd/`. `web/` (Phase 3) is added on its own branch.
