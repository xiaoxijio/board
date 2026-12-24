#!/usr/bin/env bash
set -euo pipefail
BEVDET_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
cmake -S "$BEVDET_DIR" -B "$BEVDET_DIR/build" \
  -DCMAKE_TOOLCHAIN_FILE="$BEVDET_DIR/../../cmake/cross_compile_aarch64_linux.cmake" \
  -DCMAKE_BUILD_TYPE=Release
cmake --build "$BEVDET_DIR/build" -j "${JOBS:-4}"
file "$BEVDET_DIR/sample_bevdet_occ"
