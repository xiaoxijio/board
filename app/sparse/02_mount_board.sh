#!/bin/sh
set -eu
if ! grep -qs ' /tmp/3090 ' /proc/mounts; then
  mkdir -p /tmp/3090
  mount -t nfs -o nolock,vers=3,tcp 10.10.10.16:/home/fjm/tong /tmp/3090
fi
ls -ld /tmp/3090/SparseDrive /tmp/3090/datasets/nuscenes
