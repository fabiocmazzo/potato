"""Prediction 4 of plan.md: where does the slot bias point?

uv run --group x001 python experiments/X002-slot-attention-bias/bias_probe.py \
    --ckpt runs/x002-s100/step-010000.pt --out results/X002/bias-step-010000.json

For every later mention of a name (query i), the share log(N * read_i . write_j) towards:
  same   - earlier mentions of the same name (earlier chunks only, where the bias applies);
  other  - earlier mentions of other names;
  random - random earlier-chunk tokens that are not names, at a distance within 8 tokens of a `same` target.
Also the mean share by distance over all token pairs, to see a recency prior; the mean share over each
query's earlier chunks (the shift between the current chunk and the past, 0 by construction when centred);
the attention mass of every upper head on earlier chunks with the bias and with the causal mask only; and the
write intensity of every token before normalization, by token class.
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

BINS = ((33, 64), (65, 128), (129, 256), (257, 511))


@torch.no_grad()
def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", default="data/tinystories")
    p.add_argument("--ckpt", required=True, nargs="+")
    p.add_argument("--out", required=True, help="a .json file, or a folder when several checkpoints are given")
    p.add_argument("--windows", type=int, default=512)
    p.add_argument("--device", default="cuda")
    a = p.parse_args()
    for ckpt in a.ckpt:
        out = Path(a.out) / (Path(ckpt).stem.replace(".pt", "") + ".json") if len(a.ckpt) > 1 else Path(a.out)
        one(a, ckpt, out)


@torch.no_grad()
def one(a, ckpt, out_path):
    device = torch.device(a.device)
    model, step = load(ckpt, device)
    tok = Tokenizer.from_file(str(Path(a.data) / "tokenizer.json"))
    x = windows(a.data, a.windows, seed=2026)
    lengths = first_story(x)
    rng = np.random.default_rng(11)
    gen = torch.Generator(device=device).manual_seed(12)
    blocks = len(model.upper)
    vals = {k: [[] for _ in range(blocks)] for k in ("same", "other", "random")}
    by_distance = np.zeros((blocks, len(BINS))), np.zeros(len(BINS))
    past_mean, past_count = np.zeros(blocks), 0
    mass_with, mass_without, mass_batches = 0, 0, 0
    intensity = {c: [] for c in CLASSES}
    chunk = model.chunk
    for i in range(0, len(x), 16):
        xb = torch.from_numpy(x[i:i + 16, :-1]).to(device)
        with torch.autocast(device.type, torch.bfloat16):
            _, info = model(xb, keep_attention=True, generator=gen)
        shares = torch.stack(info["shares"]).float().cpu().numpy()            # blocks, B, T, T
        mass_with = mass_with + np.array([m["with"] for m in info["earlier_mass"]])
        mass_without = mass_without + np.array([m["without"] for m in info["earlier_mass"]])
        mass_batches += 1
        strength = info["write_intensity"].float().cpu().numpy()             # B, T
        earlier = model.earlier[:xb.shape[1], :xb.shape[1]].cpu().numpy()
        for k in range(len(xb)):
            n = lengths[i + k]
            cls, name = classify(tok, x[i + k, :n + 1].tolist())
            name = name[:n]
            for p_ in range(n):
                intensity[cls[p_]].append(float(strength[k, p_]))
            rows = earlier[:n, :n].any(-1)
            e = earlier[:n, :n][rows]
            # per query: mean share over its earlier chunks; summed over queries, divided by their count below
            past_mean += ((shares[:, k, :n, :n][:, rows] * e).sum(-1) / e.sum(-1)).sum(-1)
            past_count += int(rows.sum())
            for lo, (d0, d1) in enumerate(BINS):
                q = np.arange(n)
                for _ in range(1):
                    j = q - rng.integers(d0, d1 + 1, n)
                    ok = (j >= 0) & (j // chunk < q // chunk)
                    if ok.any():
                        by_distance[0][:, lo] += shares[:, k, q[ok], j[ok]].sum(1)
                        by_distance[1][lo] += ok.sum()
            for p_ in range(n):
                if not name[p_]:
                    continue
                same = [j for j in range(p_) if name[j] == name[p_] and j // chunk < p_ // chunk]
                if not same:
                    continue
                other = [j for j in range(p_) if name[j] and name[j] != name[p_] and j // chunk < p_ // chunk]
                pool = [j for j in range(p_) if not name[j] and j // chunk < p_ // chunk]
                rand = []
                for j in same:
                    near = [c for c in pool if abs((p_ - c) - (p_ - j)) <= 8]
                    if near:
                        rand.append(int(rng.choice(near)))
                for b_ in range(blocks):
                    vals["same"][b_].append(shares[b_, k, p_, same].mean())
                    if other:
                        vals["other"][b_].append(shares[b_, k, p_, other].mean())
                    if rand:
                        vals["random"][b_].append(shares[b_, k, p_, rand].mean())
    q = lambda v: np.quantile(v, [0.1, 0.25, 0.5, 0.75, 0.9]).tolist() if v else None
    out = {"step": step, "arch": type(model).__name__, "content": model.content, "center": model.center,
           "scales": model.scales(), "queries": len(vals["same"][0]),
           "share_past_mean": (past_mean / max(1, past_count)).tolist(),
           "earlier_mass_with_bias": (mass_with / mass_batches).tolist(),
           "earlier_mass_causal_only": (mass_without / mass_batches).tolist(),
           "write_intensity": {c: {"mean": float(np.mean(v)) if v else None, "quantiles": q(v), "tokens": len(v)}
                               for c, v in intensity.items()},
           "share_mean": {k: [float(np.mean(v[b])) for b in range(blocks)] for k, v in vals.items()},
           "share_count": {k: len(v[0]) for k, v in vals.items()},
           "share_by_distance": {f"{d0}-{d1}": (by_distance[0][:, lo] / max(1, by_distance[1][lo])).tolist()
                                 for lo, (d0, d1) in enumerate(BINS)}}
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out, indent=1))
    print(json.dumps({k: out[k] for k in ("step", "share_mean", "share_past_mean", "earlier_mass_with_bias",
                                          "earlier_mass_causal_only")}), flush=True)


if __name__ == "__main__":
    main()
