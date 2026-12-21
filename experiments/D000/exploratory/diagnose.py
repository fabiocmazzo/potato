"""Exploratory diagnostics with frozen weights. Never reads or builds an official set.

uv run python experiments/D000/exploratory/diagnose.py build-length
uv run python experiments/D000/exploratory/diagnose.py length  CHECKPOINT OUT.json [DEVICE]
uv run python experiments/D000/exploratory/diagnose.py depth   CHECKPOINT OUT.json [DEVICE]
uv run python experiments/D000/exploratory/diagnose.py rounds  CHECKPOINT OUT.json [DEVICE]
uv run python experiments/D000/exploratory/diagnose.py chain   CHECKPOINT OUT.json [DEVICE]
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from potato.data import MISSING, Dataset, build
from potato.depth_report import PATH as DEPTH_PATH
from potato.depth_report import cases
from potato.heuristics import initial_world
from potato.models import ARMS
from potato.persistence import mean
from potato.world import NONE, Kind, Type

LENGTHS, DEPTHS, ROUNDS = (30, 100, 300), (4, 5, 6), (1, 2, 4, 8, 12, 16, 24)
LENGTH_PATH = "data/diagnostic/length-{}.npz"


def load(checkpoint, device):
    saved = torch.load(checkpoint, map_location=device, weights_only=False)
    model = ARMS[saved["meta"]["arm"]]().to(device).eval()
    model.load_state_dict(saved["model"])
    return model, {"exploratory": True, "arm": saved["meta"]["arm"], "seed": saved["meta"]["seed"],
                   "step": saved["step"], "device": device}


@torch.no_grad()
def run(model, data, decoders=None, size=250):
    """Answers for every query. With `decoders`, the final slots are reused for each number of decoder rounds."""
    gen = torch.Generator(data.device).manual_seed(0)
    torch.manual_seed(0)                                # the Transformer arms draw positions
    own = model.read.rounds if decoders else None
    out = {k: [] for k in (decoders or (None,))}
    for i in range(0, len(data), size):
        batch, target, _ = data.batch(torch.arange(i, min(i + size, len(data)), device=data.device), gen)
        if decoders:
            h, ent = model.states(batch)
            z = torch.tanh(model.ask(model.io.queries(batch, ent)))
            memory = torch.cat([h, ent], -1)
        for k in out:
            if k is None:
                logits = model(batch)
            else:
                model.read.rounds = k
                logits = model.io.answer(model.read(z, memory), batch)
            ok = target != MISSING
            ce = F.cross_entropy(logits.float().flatten(0, 1), target.where(ok, 0).flatten(), reduction="none").view_as(target)
            # Answers as booleans per entity: compared across queries by the slot they name.
            out[k].append(torch.stack([(logits.argmax(-1) == target) & ok, ce, logits.argmax(-1), ok], -1).float().cpu())
    if decoders:
        model.read.rounds = own
    res = {k: torch.cat(v).numpy() for k, v in out.items()}
    return res if decoders else res[None]


def by_depth(r, data, query=0):
    d = data.data["query"][:, query, 3].cpu().numpy()
    asked = r[:, query, 3] > 0
    return {int(k): {"accuracy": mean(r[asked & (d == k), query, 0] > 0), "cross_entropy": mean(r[asked & (d == k), query, 1])}
            for k in sorted(set(d[asked]))}


def summary(r, data):
    return {"accuracy": mean(r[:, 0, 0] > 0), "cross_entropy": mean(r[:, 0, 1]), "by_depth": by_depth(r, data)}


def length(model, device):
    out = {}
    for n in LENGTHS:
        data = Dataset(LENGTH_PATH.format(n), device)
        t = time.time()
        r = run(model, data, size=100 if n == 300 else 250)
        seconds = time.time() - t
        moved, rules = cases(data)
        none = data.data["query"][:, :, 2].cpu().numpy() == 14
        out[n] = {"sha256": data.sha256, "seconds": round(seconds, 1), **summary(r, data),
                  "item_moved": mean(r[moved, 0, 0] > 0), "item_never_moved": mean(r[~moved, 0, 0] > 0),
                  "container_excluding_none": mean(r[~none[:, 1], 1, 0] > 0),
                  "holder_excluding_none": mean(r[~none[:, 2], 2, 0] > 0),
                  "rules": {k: mean(v) for k, v in rules.items()}}
    return out


def depth(model, device):
    out = {}
    for d in DEPTHS:
        data = Dataset(DEPTH_PATH.format(d), device)
        r = run(model, data)
        out[d] = {"accuracy": mean(r[:, 0, 0] > 0), "cross_entropy": mean(r[:, 0, 1]),
                  "shallow_control": mean(r[r[:, 3, 3] > 0, 3, 0] > 0)}
    return {"mean_accuracy": float(np.mean([v["accuracy"]["mean"] for v in out.values()])), "depths": out}


def rounds(model, device):
    """Decoder rounds with updates as trained, then update rounds with the decoder as trained."""
    sets = {"S0": "data/valid.npz", **{f"depth-{d}": DEPTH_PATH.format(d) for d in DEPTHS}}
    out = {"trained_rounds": {"update": model.update.rounds, "decoder": model.read.rounds}, "decoder": {}, "update": {}}
    own = model.update.rounds
    for name, path in sets.items():
        data = Dataset(path, device)
        for k, r in run(model, data, ROUNDS).items():
            out["decoder"].setdefault(k, {})[name] = summary(r, data)
        for k in ROUNDS:
            model.update.rounds = k
            out["update"].setdefault(k, {})[name] = summary(run(model, data), data)
        model.update.rounds = own
    return out


def chain(model, device):
    """Ask the location of the item and of every object or container above it in the same trajectory."""
    out, rows = {}, []
    for d in DEPTHS:
        data = Dataset(DEPTH_PATH.format(d), device)
        raw = {k: v.cpu().numpy() for k, v in data.data.items()}
        ev = lambda a: [(Kind(int(r[0])), tuple(int(v) for v in r[1:] if v >= 0)) for r in a]
        query = np.zeros((len(data), 6, 4), np.int8)
        query[..., 0], query[..., 2] = int(Kind.Q_LOCATION), MISSING
        for i in range(len(data)):
            types = tuple(int(t) for t in raw["types"][i])
            w = initial_world(types, ev(raw["init"][i]))
            for k, a in ev(raw["actions"][i, :raw["length"][i]]):
                w.apply(k, a)
            x = int(raw["query"][i, 0, 1])
            items = [x] + [j for j in w.chain(x) if types[j] in (Type.OBJECT, Type.CONTAINER)]
            assert w.location(x) == raw["query"][i, 0, 2]
            for j, y in enumerate(items):
                query[i, j] = int(Kind.Q_LOCATION), y, w.location(x), w.depth(y)
        data.data["query"] = torch.from_numpy(query).to(device)
        r = run(model, data)
        for j in range(5):                                          # child j, parent j + 1
            both = r[:, j + 1, 3] > 0
            for i in np.flatnonzero(both):
                rows.append((d, query[i, j, 3], r[i, j, 0], r[i, j + 1, 0], r[i, j, 2] == r[i, j + 1, 2]))
        out[d] = {"accuracy_by_depth_of_ancestor": {int(k): mean(r[..., 0][(query[..., 3] == k) & (r[..., 3] > 0)] > 0)
                                                    for k in sorted(set(query[..., 3][r[..., 3] > 0]))}}
    a = np.array(rows)
    for child in range(2, 7):
        m = a[a[:, 1] == child]
        if len(m):
            right, wrong = m[m[:, 3] > 0], m[m[:, 3] == 0]
            out[f"child_at_{child}"] = {"right_when_parent_right": mean(right[:, 2] > 0), "right_when_parent_wrong": mean(wrong[:, 2] > 0),
                                        "same_answer_when_parent_wrong": mean(wrong[:, 4] > 0)}
    return out


def main(what, checkpoint, out, device="cpu"):
    torch.set_num_threads(2)
    model, info = load(checkpoint, device)
    result = {**info, "diagnostic": what, "result": {"length": length, "depth": depth, "rounds": rounds, "chain": chain}[what](model, device)}
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    Path(out).write_text(json.dumps(result, indent=1) + "\n")


if __name__ == "__main__":
    if sys.argv[1] == "build-length":
        for n in LENGTHS:
            build("exploratory-length", f"S1-{n}", 4000, LENGTH_PATH.format(n))
    else:
        main(*sys.argv[1:])
