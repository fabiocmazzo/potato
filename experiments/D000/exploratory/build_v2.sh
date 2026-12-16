#!/bin/bash
# Generator V2 data, same split names and sizes as V1, in data/v2/. Resumable: run again after an interruption.
cd "$(dirname "$0")/../../.." || exit 1
set -e
mkdir -p data/v2/diagnostic
run() { [ -s "$4" ] && { echo "$4 exists"; return; }; echo "$(date '+%F %T') $4"; uv run python -m potato.data "$@"; }
run valid S0-v2 4000 data/v2/valid.npz
for d in 4 5 6; do run exploratory-depth S5-$d-v2 4000 data/v2/diagnostic/depth-$d.npz; done
run train S0-v2 2000000 data/v2/train.npz
echo "$(date '+%F %T') done"
sha256sum data/v2/*.npz data/v2/diagnostic/*.npz src/potato/calibration-v2.json src/potato/generate.py > data/v2/sha256.txt
