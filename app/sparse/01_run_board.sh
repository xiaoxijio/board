#!/bin/sh
set -eu
APP=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
SAMPLES=$(CDPATH= cd -- "$APP/../.." && pwd)
SDK=$(CDPATH= cd -- "$SAMPLES/../../../../.." && pwd)
export LD_LIBRARY_PATH="$APP:$SAMPLES/third_party/opencv/lib/aarch64:$SAMPLES/../libs:$SDK/main/component/system/smr/out:/opt/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
cd "$APP"
exec ./sample_sparse "$@"
