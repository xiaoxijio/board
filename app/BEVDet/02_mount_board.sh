#!/bin/sh
# Run on the LQ560 board. Mounts the 3090 export containing code, model, bins and dataset.
set -eu
if ! grep -qs ' /tmp/3090 ' /proc/mounts; then
    mkdir -p /tmp/3090
    mount -t nfs -o nolock,vers=3,tcp,rsize=1048576,wsize=1048576 10.10.10.16:/home/fjm/tong /tmp/3090
fi
ls -ld /tmp/3090/sdk/main/component/media/npu/samples/app/BEVDet /tmp/3090/datasets/nuscenes
