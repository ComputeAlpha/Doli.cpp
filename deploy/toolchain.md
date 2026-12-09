# Toolchain pin

The NVIDIA driver and CUDA toolkit are frozen for as long as the Titan V
(Volta, sm_70) is in the machine: driver branch 580 is the last to support
Volta. CMake refuses any toolkit other than 12.8 unless
`-DDOLI_ALLOW_OTHER_CUDA=ON` is passed.

## Recorded on the build machine (2026-11-27)

| Component | Version | Notes |
|---|---|---|
| OS | Ubuntu 24.04 LTS | |
| NVIDIA driver | 580.178.04 | Branch 580; do not upgrade past it |
| CUDA toolkit | 12.8.61 | `/usr/local/cuda-12.8`. 12.6 is also installed; presets select 12.8 by path |
| GCC | 13.3.0 | Host compiler for both C++ and nvcc |
| CMake | 3.28.3 | |
| Ninja | 1.11.1 | |
| GoogleTest | 1.14.0 | `libgtest-dev` |
| spdlog | 1.12.0 | `libspdlog-dev` |
| ccache | 4.9.1 | Optional |
| clang-format | 18.1.3 | Optional |
| Drogon | 1.9.14 | Built from source by `deploy/build-drogon.sh` into `~/.local/opt/doli-deps` (static, PostgreSQL only). 1.8.7 (`libdrogon-dev`) cannot stream SSE without blocking an IO thread. Without it, configure warns and skips doli-server and its HTTP tests |
| libjpeg-turbo, libpng | 2.1.5, 1.6.43 | `libjpeg-turbo8-dev libpng-dev`; image input |
| PostgreSQL | 16.16 | `postgresql-16`; client `libpq-dev` |
| pgvector | 0.6.0 | `postgresql-16-pgvector`; HNSW needs ≥ 0.5 |

## Build targets

| Device | Architecture | Build flag |
|---|---|---|
| RTX 3080 Ti, PCI 0000:01:00.0, CUDA ordinal 0 | sm_86 | `86-real` |
| Titan V, PCI 0000:03:00.0, CUDA ordinal 1 | sm_70 | `70-real` |
| Ryzen 5 9600X | Zen 5, AVX-512 | `-march=znver4` (newest GCC 13 target; Zen 5 is a superset) |

Real SASS only, no PTX. nvcc warns that pre-sm_75 offline compilation is
deprecated; that warning is suppressed on purpose. CUDA ordinals are pinned to
PCI bus order (`CUDA_DEVICE_ORDER=PCI_BUS_ID`) so they match `nvidia-smi`.

## Packages

```bash
sudo apt install build-essential g++-13 cmake ninja-build git \
  libgtest-dev libspdlog-dev ccache clang-format
# doli-server (Phase 2): PostgreSQL 16 + pgvector, image codecs, Markdown parser
sudo apt install libpq-dev libjpeg-turbo8-dev libpng-dev nlohmann-json3-dev libcmark-gfm-dev \
  uuid-dev zlib1g-dev libssl-dev postgresql-16 postgresql-16-pgvector   # then deploy/postgres.md
deploy/build-drogon.sh            # Drogon 1.9.14 + Trantor into ~/.local/opt/doli-deps (as yourself, not sudo)
# libdrogon-dev (1.8.7) is no longer used: `sudo apt remove libdrogon-dev` is safe
# CUDA 12.8 from NVIDIA's repository, pinned:
sudo apt install cuda-toolkit-12-8
sudo apt-mark hold cuda-toolkit-12-8 nvidia-driver-580
```

## Checking a machine

```bash
cmake --preset release && cmake --build --preset release
./build/release/bin/doli-info     # exit 0 = CPU baseline met, both GPUs run their own SASS
ctest --preset all
```
