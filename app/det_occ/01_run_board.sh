#!/bin/sh
set -eu
DET_OCC_DIR=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
SAMPLES_DIR=$(CDPATH= cd -- "$DET_OCC_DIR/../.." && pwd)
SDK_DIR=$(CDPATH= cd -- "$SAMPLES_DIR/../../../../.." && pwd)
export LD_LIBRARY_PATH="$DET_OCC_DIR:$SAMPLES_DIR/third_party/opencv/lib/aarch64:$SAMPLES_DIR/../libs:$SDK_DIR/main/component/system/smr/out:/opt/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
cd "$DET_OCC_DIR"
exec ./sample_det_occ "$@"
