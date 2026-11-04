#!/usr/bin/env bash
set -euo pipefail
DET_OCC_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
cmake -S "$DET_OCC_DIR" -B "$DET_OCC_DIR/build" \
  -DCMAKE_TOOLCHAIN_FILE="$DET_OCC_DIR/../../cmake/cross_compile_aarch64_linux.cmake" \
  -DCMAKE_BUILD_TYPE=Release
cmake --build "$DET_OCC_DIR/build" -j "${JOBS:-4}"
file "$DET_OCC_DIR/sample_det_occ"
