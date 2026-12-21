"""Exploratory: the narrower oracles of narrow-oracle.md.

uv run python experiments/D000/exploratory/narrow_oracle.py OUT.json CHECKPOINT...
"""
import json
import sys
from collections import Counter
from pathlib import Path
from random import Random

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).parent))
from limit_oracle import LIMIT, effect, load, moved      # noqa: E402
from validity import answers                              # noqa: E402

from potato.data import MISSING, NONE_CLASS, Dataset     # noqa: E402
from potato.depth_report import DEPTHS, PATH             # noqa: E402
from potato.heuristics import initial_world              # noqa: E402
from potato.models import ARMS                           # noqa: E402
from potato.persistence import mean                      # noqa: E402
from potato.world import NONE, Kind                      # noqa: E402

RULES = ("L-contents", "L-insert", "L-create")


def contents_too_deep(w, args):
    x = args[1]
    inner = [i for i in range(len(w.parent)) if i != x and w.parent[i] != NONE and w.inside(i, x)]
    if not inner:
        return False
    after = w.copy()
    after.force(Kind.INSERT, args)
    return any(after.depth(i) > LIMIT and after.depth(i) > w.depth(i) for i in inner)


def rejects(rule, w, k, a):
    create = effect(w, k, a)[1]
    if rule == "L-create":
        return create
    if k != Kind.INSERT:
        return False
    return create if rule == "L-insert" else contents_too_deep(w, a)


def play(types, init, actions, rule=None, refuse=()):
    w, rejected, ordinary = initial_world(types, init), [], []
    for t, (k, a) in enumerate(actions):
        if not all(w.conditions(k, a)):
            continue
        if t in refuse or (rule and rejects(rule, w, k, a)):
            rejected.append(k.name)
            continue
        if moved(k, a) is not None and not effect(w, k, a)[1]:
            ordinary.append(t)
        w.force(k, a)
    return w, rejected, ordinary


def oracles(d):
    out, kinds = {k: [] for k in ("truth", *RULES, "placebo")}, Counter()
    for i, (types, init, actions, query) in enumerate(load(PATH.format(d))):
        ask = lambda w: [NONE_CLASS if (a := w.answer(Kind(int(q[0])), int(q[1]))) == NONE else a for q in query]
        true, _, ordinary = play(types, init, actions)
        out["truth"].append(ask(true))
        for rule in RULES:
            w, rejected, _ = play(types, init, actions, rule)
            out[rule].append(ask(w))
            if rule == "L-contents":
                n = len(rejected)
                kinds.update(rejected)
        pick = Random(f"narrow-placebo/{d}/{i}").sample(ordinary, min(n, len(ordinary)))
        out["placebo"].append(ask(play(types, init, actions, refuse=set(pick))[0]))
    return {k: np.array(v) for k, v in out.items()}, kinds


def compare(s, o, asked, q):
    s, t = s[asked, q], o["truth"][asked, q]
    wrong, rate = s != t, lambda v: mean(v) if len(v) > 1 else None
    out = {"accuracy": mean(~wrong)}
    for name in (*RULES, "placebo"):
        a = o[name][asked, q]
        differ = a != t
        out[name] = {"differs": mean(differ), "accuracy_where_equal": rate(~wrong[~differ]),
                     "accuracy_where_different": rate(~wrong[differ]), "follows_where_different": rate((s == a)[differ]),
                     "errors_matching": rate((s == a)[wrong])}
    c, b = o["L-contents"][asked, q], o["L-create"][asked, q]
    out["errors_matching_create_not_contents"] = rate(((s == b) & (s != c))[wrong])
    out["errors_matching_contents_not_insert_empty"] = rate(((s == c) & (o["L-insert"][asked, q] != c))[wrong])
    out["errors_matching_none_of_them"] = rate(np.all([s != o[r][asked, q] for r in RULES], 0)[wrong])
    return out


def main(out, *checkpoints):
    torch.set_num_threads(2)
    data, o, kinds = {}, {}, {}
    for d in DEPTHS:
        data[d] = Dataset(PATH.format(d))
        o[d], kinds[d] = oracles(d)
        assert np.array_equal(o[d]["truth"][:, :3], data[d].data["query"][:, :3, 2].numpy())
    pooled = {k: np.concatenate([o[d][k] for d in DEPTHS]) for k in o[4]}
    every = np.concatenate([data[d].data["query"][..., 2].numpy() != MISSING for d in DEPTHS])
    result = {"exploratory": True, "limit": LIMIT, "rejected_by_L_contents": {d: dict(k) for d, k in kinds.items()}, "models": {}}
    for c in checkpoints:
        saved = torch.load(c, map_location="cpu", weights_only=False)
        model = ARMS[saved["meta"]["arm"]]().eval()
        model.load_state_dict(saved["model"])
        said = {d: answers(model, data[d]) for d in DEPTHS}
        both = np.concatenate([said[d] for d in DEPTHS])
        result["models"][saved["meta"]["arm"]] = {
            "seed": saved["meta"]["seed"], "step": saved["step"],
            **{n: compare(both, pooled, every[:, q], q) for q, n in enumerate(("location", "container", "holder", "shallow"))},
            "location_by_depth": {d: compare(said[d], o[d], (data[d].data["query"][..., 2].numpy() != MISSING)[:, 0], 0) for d in DEPTHS}}
    Path(out).write_text(json.dumps(result, indent=1) + "\n")


if __name__ == "__main__":
    main(*sys.argv[1:])
