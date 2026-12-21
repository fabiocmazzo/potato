#!/bin/bash
# POTATO-B on generator V2 data, seed 100, same settings as the V1 pilot. Waits for the V2 build. Resumes from last.pt.
cd "$(dirname "$0")/../../.." || exit 1
until [ -s data/v2/sha256.txt ]; do sleep 30; done
out=runs/v2-POTATO-B-s100
mkdir -p "$out"
nvidia-smi --query-gpu=timestamp,power.draw,memory.used,utilization.gpu,temperature.gpu \
  --format=csv,noheader,nounits -l 10 >> "$out/gpu.csv" &
monitor=$!
echo "== POTATO-B V2, $(date '+%F %T')" | tee -a "$out/times.txt"
uv run python -m potato.train --arm POTATO-B --seed 100 --train data/v2/train.npz --valid data/v2/valid.npz \
  --out "$out" --keep-every 1000 --compile
code=$?
echo "== end $(date '+%F %T') code $code" | tee -a "$out/times.txt"
kill $monitor
exit $code
