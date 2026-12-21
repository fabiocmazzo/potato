"""Write intensity before normalization (sum over slots of the head-averaged write attention), by token class.
Works for any arm of X001/X002, so the X002 measure can be compared with X001.

uv run --group x001 python experiments/X002-slot-attention-bias/write_intensity.py CKPT OUT [--device cpu]
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).parents[1] / "X001-tinystories"))
from probe import CLASSES, classify, first_story, load, windows  # noqa: E402
from tokenizers import Tokenizer  # noqa: E402


@torch.no_grad()
def main():
    p = argparse.ArgumentParser()
    p.add_argument("ckpt")
    p.add_argument("out")
    p.add_argument("--data", default="data/tinystories")
    p.add_argument("--windows", type=int, default=512)
    p.add_argument("--device", default="cuda")
    a = p.parse_args()
    device = torch.device(a.device)
    model, step = load(a.ckpt, device)
    tok = Tokenizer.from_file(str(Path(a.data) / "tokenizer.json"))
    x = windows(a.data, a.windows, seed=2026)               # the windows of bias_probe.py
    lengths = first_story(x)
    gen = torch.Generator(device=device).manual_seed(12)
    values = {c: [] for c in CLASSES}
    for i in range(0, len(x), 16):
        xb = torch.from_numpy(x[i:i + 16, :-1]).to(device)
        with torch.autocast(device.type, torch.bfloat16):
            _, info = model(xb, keep_attention=True, generator=gen)
        w = info["writes"].float().mean(2).permute(0, 1, 3, 2).flatten(1, 2).sum(-1).cpu().numpy()   # B, T
        for k in range(len(xb)):
            n = lengths[i + k]
            cls, _ = classify(tok, x[i + k, :n + 1].tolist())
            for q in range(n):
                values[cls[q]].append(float(w[k, q]))
    out = {"step": step, "ckpt": a.ckpt, "windows": a.windows,
           "write_intensity": {c: {"mean": float(np.mean(v)), "tokens": len(v),
                                   "quantiles": np.quantile(v, [0.1, 0.25, 0.5, 0.75, 0.9]).tolist()}
                               for c, v in values.items()}}
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(out, indent=1))
    print(json.dumps({c: round(v["mean"], 3) for c, v in out["write_intensity"].items()}))


if __name__ == "__main__":
    main()
