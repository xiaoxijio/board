#!/usr/bin/env bash
set -euo pipefail
DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
cmake -S "$DIR" -B "$DIR/build" -DCMAKE_TOOLCHAIN_FILE="$DIR/../../cmake/cross_compile_aarch64_linux.cmake" -DCMAKE_BUILD_TYPE=Release
cmake --build "$DIR/build" -j "${JOBS:-4}"
file "$DIR/sample_sparse"
