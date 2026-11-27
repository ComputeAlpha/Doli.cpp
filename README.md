# Doli.ai

An on-demand personal assistant that lives within the system (HPCMXD-AV12G-12T64) to help with day-to-day tasks and data analysis.

Fully local: a purpose-built inference engine for Inkling 2 Mini across an RTX 3080 Ti and a Titan V, a C++ backend with project-scoped retrieval, and a web interface.

- Specification: [`docs/doli_spec.md`](docs/doli_spec.md)
- Delivery plan: [`docs/doli_plan.md`](docs/doli_plan.md)
- Toolchain pin: [`deploy/toolchain.md`](deploy/toolchain.md)

## Build

Requires Ubuntu 24.04, GCC 13, CMake 3.28+, Ninja, CUDA 12.8 (driver branch 580), GoogleTest and spdlog. See `deploy/toolchain.md`.

```bash
cmake --preset release            # or: debug, relwithdebinfo, cpu-only
cmake --build --preset release
./build/release/bin/doli-info     # build info, CPU features, GPUs, per-card smoke kernel
```

## Tests

Every test has a label: `unit` (no hardware), `cpu-model` (needs GGUF files), `gpu`, `bench`.

```bash
ctest --preset unit               # no hardware needed
ctest --preset gpu                # needs the GPUs
ctest --preset all                # everything except benchmarks
```

## Layout

```
engine/        inference engine (Phase 1)
  common/      build info, logging
  backend/     cpu (AVX-512), cuda (sm_70 + sm_86)
  gguf/ tokenizer/ tensor/ kv/ sampler/ graph/ mtp/ vision/ placement/ telemetry/ ipc/
  tools/       doli-info; later bench, validate, inventory, replay
  tests/
cmake/         build helpers (doli_add_module, doli_add_tool, doli_add_test)
deploy/        toolchain pin; later systemd units
docs/          spec and plan
```

`server/` (Phase 2) and `web/` (Phase 3) are added on their own branches.
