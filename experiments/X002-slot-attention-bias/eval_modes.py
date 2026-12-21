"""Validation loss of every checkpoint in every mode of its model, on the windows train.py evaluates on.

uv run --group x001 python experiments/X002-slot-attention-bias/eval_modes.py runs/x002-s100 results/X002/modes.json
"""
import json
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).parents[1] / "X001-tinystories"))
from probe import load  # noqa: E402
from train import Windows, evaluate  # noqa: E402


def main(run, out, data="data/tinystories"):
    device = torch.device("cuda")
    valid = Windows(data, "valid", 512)
    rows = []
    for ckpt in sorted(Path(run).glob("step-*.pt")):
        model, step = load(ckpt, device)
        row = {"step": step, **evaluate(model, valid, device)}
        rows.append(row)
        print(json.dumps(row), flush=True)
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    Path(out).write_text(json.dumps(rows, indent=1))


if __name__ == "__main__":
    main(*sys.argv[1:])
