#!/usr/bin/env bash
# Builds Drogon (with its bundled trantor) from source into a private prefix.
#
#   deploy/build-drogon.sh [PREFIX]     default: ~/.local/opt/doli-deps
#
# Why not Ubuntu's libdrogon-dev (1.8.7): its only streaming response pulls
# data inside the IO thread until the stream ends, so every open SSE stream
# would stall all other connections on that thread. Drogon 1.9 added
# asynchronous stream responses, which doli-server needs for
# POST /api/chats/{id}/messages and GET /api/live.
#
# The build is static, with PostgreSQL as the only database driver. CMake
# finds it through DOLI_DROGON_ROOT (cmake/DoliDrogon.cmake), which defaults
# to the same prefix.
set -euo pipefail

DROGON_TAG=v1.9.14
if [[ $EUID -eq 0 && $# -eq 0 ]]; then
  # Under sudo, $HOME is /root, which the build user cannot read.
  echo "run this as the user that builds Doli (no sudo), or give the prefix explicitly" >&2
  exit 1
fi
PREFIX="${1:-$HOME/.local/opt/doli-deps}"
WORK="$(mktemp -d "${TMPDIR:-/tmp}/doli-drogon-XXXXXX")"
trap 'rm -rf "$WORK"' EXIT

echo "drogon ${DROGON_TAG} -> ${PREFIX}"
git clone --quiet --depth 1 --branch "$DROGON_TAG" --recurse-submodules --shallow-submodules \
  https://github.com/drogonframework/drogon.git "$WORK/drogon"

cmake -S "$WORK/drogon" -B "$WORK/build" -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_INSTALL_PREFIX="$PREFIX" \
  -DCMAKE_POSITION_INDEPENDENT_CODE=ON \
  -DBUILD_SHARED_LIBS=OFF \
  -DBUILD_CTL=OFF -DBUILD_EXAMPLES=OFF -DBUILD_TESTING=OFF \
  -DBUILD_ORM=ON -DBUILD_POSTGRESQL=ON -DBUILD_MYSQL=OFF -DBUILD_SQLITE=OFF -DBUILD_REDIS=OFF \
  -DBUILD_BROTLI=OFF -DBUILD_YAML_CONFIG=OFF -DUSE_SUBMODULE=ON
cmake --build "$WORK/build" -j"$(nproc)"
cmake --install "$WORK/build"
echo "$DROGON_TAG" > "$PREFIX/DROGON_VERSION"
echo "installed drogon ${DROGON_TAG} in ${PREFIX}"
