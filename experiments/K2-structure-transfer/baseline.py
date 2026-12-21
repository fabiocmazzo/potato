"""Saved X001 / X002-B checkpoints on the final K2 probes: is there room, and do the sentences read naturally?
Inference only; not a K2 result.

uv run --group x001 python experiments/K2-structure-transfer/baseline.py --out results/K2/baseline.json
"""
import argparse
import json
import sys
from pathlib import Path

import torch
from tokenizers import Tokenizer

sys.path[:0] = [str(Path(__file__).parent), str(Path(__file__).parents[1] / "X001-tinystories")]
import probe  # noqa: E402  (X001)
from probes import score_natural, score_pairs  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--out", required=True)
ap.add_argument("--device", default="cpu")
ap.add_argument("--ckpts", nargs="+", default=[f"runs/{r}/step-{s:06d}.pt" for r in ("x001-s100", "x002b-s100")
                                                for s in (3000, 10000)])
a = ap.parse_args()
device = torch.device(a.device)
tok = Tokenizer.from_file("data/tinystories/tokenizer.json")
pairs = [json.loads(x) for x in open("data/K2/probes/pairs.jsonl")]
items = [json.loads(x) for x in open("data/K2/probes/natural.jsonl")]
res = {}
for c in a.ckpts:
    model, _ = probe.load(c, device)
    gen = torch.Generator(device=device)

    def run(x):
        return model(x, generator=gen.manual_seed(0))
    res[c] = {"pairs": score_pairs(run, pairs, tok, device), "natural": score_natural(run, items, device)}
    print(c, {k: round(100 * v["accuracy"], 1) for k, v in res[c]["pairs"].items()},
          "mass", round(res[c]["pairs"]["mean"]["mass"], 2), {k: round(v, 3) for k, v in res[c]["natural"].items()}, flush=True)
    Path(a.out).write_text(json.dumps(res, indent=1))
