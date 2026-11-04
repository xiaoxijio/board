#!/bin/sh
# Run on the LQ560 board. The 3090 export is already configured for this board.
set -eu
if ! grep -qs ' /tmp/3090 ' /proc/mounts; then
    mkdir -p /tmp/3090
    mount -t nfs -o nolock,vers=3,tcp 10.10.10.16:/home/fjm/tong /tmp/3090
fi
ls -ld /tmp/3090/sdk/main/component/media/npu/samples/app/det_occ /tmp/3090/datasets/nuscenes
