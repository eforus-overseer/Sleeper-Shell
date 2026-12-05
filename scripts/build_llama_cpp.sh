#!/usr/bin/env bash
# Build llama.cpp's quantize and server binaries next to the home directory.
# The checkout is not part of this repository.
set -euo pipefail
ROOT="${LLAMA_CPP_DIR:-$HOME/llama.cpp}"
if [[ ! -d "$ROOT/.git" ]]; then
  git clone --depth 1 https://github.com/ggml-org/llama.cpp.git "$ROOT"
fi
# /usr/bin/c++ may be Clang, which does not see GCC's libstdc++ by default.
CXX_BIN="${CXX:-g++}"
CC_BIN="${CC:-gcc}"
cmake -S "$ROOT" -B "$ROOT/build" -DCMAKE_BUILD_TYPE=Release -DGGML_NATIVE=ON \
  -DCMAKE_C_COMPILER="$CC_BIN" -DCMAKE_CXX_COMPILER="$CXX_BIN"
cmake --build "$ROOT/build" -j"$(nproc)" --target llama-quantize llama-cli llama-server
echo "llama.cpp ready under $ROOT"
