"""Exploratory: accuracy at unseen depths, on a set that is not the official S5.

uv run python -m potato.depth_report build                       # once; no model involved
uv run python -m potato.depth_report CHECKPOINT OUT.json [DEVICE]
"""
import json
import sys
from pathlib import Path

import numpy as np
import torch

from .data import MISSING, NONE_CLASS, Dataset, build
from .heuristics import PARTIAL_TRACKERS, SHORTCUTS
from .models import ARMS
from .persistence import mean
from .s0_report import history
from .world import Kind

DEPTHS, CASES = (4, 5, 6), 4000
SPLIT = "exploratory-depth"           # its own random stream, never used by an official set
PATH = "data/diagnostic/depth-{}.npz"


@torch.no_grad()
def answers(model, data, size=500):
    gen = torch.Generator(data.device).manual_seed(0)
    right, depth, asked = [], [], []
    for i in range(0, len(data), size):
        batch, target, d = data.batch(torch.arange(i, min(i + size, len(data)), device=data.device), gen)
        right.append(model(batch).argmax(-1) == target)
        depth.append(d)
        asked.append(target != MISSING)
    return (torch.cat(x).cpu().numpy() for x in (right, depth, asked))


def cases(data):
    """Whether the queried item changed place, and what each simple rule answers."""
    d = {k: v.cpu().numpy() for k, v in data.data.items()}
    ev = lambda a: [(Kind(int(r[0])), tuple(int(v) for v in r[1:] if v >= 0)) for r in a]
    moved, rules = [], {k: [] for k in (*SHORTCUTS, *PARTIAL_TRACKERS)}
    for i in range(len(data)):
        types, init = tuple(int(t) for t in d["types"][i]), ev(d["init"][i])
        actions, x, end = ev(d["actions"][i, :d["length"][i]]), int(d["query"][i, 0, 1]), int(d["query"][i, 0, 2])
        moved.append(history(types, init, actions, x)["stratum"] != "persistence")
        for k, f in {**SHORTCUTS, **PARTIAL_TRACKERS}.items():
            rules[k].append(f(types, init, actions, x) == end)
    return np.array(moved), {k: np.array(v) for k, v in rules.items()}


def report(model, data):
    right, depth, asked = answers(model, data)
    moved, rules = cases(data)
    length, loc = data.data["length"].cpu().numpy(), right[:, 0]
    none = data.data["query"][:, :, 2].cpu().numpy() == NONE_CLASS
    return {"cases": len(data), "sha256": data.sha256, "location": mean(loc),
            "shallow_control": mean(right[asked[:, 3], 3]),
            "shallow_control_by_depth": {k: mean(right[asked[:, 3] & (depth[:, 3] == k), 3]) for k in (1, 2, 3)},
            "item_moved": mean(loc[moved]), "item_never_moved": mean(loc[~moved]),
            "by_actions": {"8-10": mean(loc[length <= 10]), "11-13": mean(loc[(length > 10) & (length < 14)]),
                           "14-16": mean(loc[length > 13])},
            "container_excluding_none": mean(right[~none[:, 1], 1]), "holder_excluding_none": mean(right[~none[:, 2], 2]),
            "rules": {k: mean(v) for k, v in rules.items()}}


def main(checkpoint, out, device="cpu"):
    torch.set_num_threads(2)
    saved = torch.load(checkpoint, map_location=device, weights_only=False)
    model = ARMS[saved["meta"]["arm"]]().to(device)
    model.load_state_dict(saved["model"])
    model.eval()
    by_depth = {d: report(model, Dataset(PATH.format(d), device)) for d in DEPTHS}
    result = {"exploratory": True, "arm": saved["meta"]["arm"], "seed": saved["meta"]["seed"], "step": saved["step"],
              "split": SPLIT, "mean_location": float(np.mean([r["location"]["mean"] for r in by_depth.values()])),
              "depths": by_depth}
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    Path(out).write_text(json.dumps(result, indent=1) + "\n")


if __name__ == "__main__":
    if sys.argv[1] == "build":
        for d in DEPTHS:
            build(SPLIT, f"S5-{d}", CASES, PATH.format(d))
    else:
        main(*sys.argv[1:])
