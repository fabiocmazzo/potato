#!/bin/bash
# Exploratory pilot of the controls, seed 100, one after the other. Resumes from last.pt if run again.
cd "$(dirname "$0")/../../.." || exit 1
failed=0
for arm in POTATO-C Transformer Transformer-L GRU Transformer+GRU; do
  out=runs/pilot-$arm-s100
  [ -s "$out/valid_correct.npy" ] && { echo "$arm: already finished"; continue; }
  mkdir -p "$out"
  nvidia-smi --query-gpu=timestamp,power.draw,memory.used,utilization.gpu,temperature.gpu \
    --format=csv,noheader,nounits -l 10 >> "$out/gpu.csv" &
  monitor=$!
  echo "== $arm, $(date '+%F %T')" | tee -a "$out/times.txt"
  uv run python -m potato.train --arm "$arm" --seed 100 --train data/train.npz --valid data/valid.npz \
    --out "$out" --keep-every 1000 --compile || { failed=1; echo "== $arm FAILED"; }
  echo "== end $(date '+%F %T')" | tee -a "$out/times.txt"
  kill $monitor
done
exit $failed
