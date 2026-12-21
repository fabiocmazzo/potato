"""Exploratory: redraw the identity vectors of fixed trajectories. See identity.md.

uv run python experiments/D000/exploratory/identity.py CHECKPOINT OUT.json [PER_STRATUM DRAWS CASES]
"""
import json
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch

from potato.data import ID_DIM, MISSING, N_ENTITIES, Dataset
from potato.depth_report import DEPTHS, PATH
from potato.heuristics import initial_world
from potato.models import ARMS
from potato.persistence import mean
from potato.world import Kind, Type


def chains(data):
    """Replace the queries by the location of the item and of each object or container above it."""
    raw = {k: v.numpy() for k, v in data.data.items()}
    ev = lambda a: [(Kind(int(r[0])), tuple(int(v) for v in r[1:] if v >= 0)) for r in a]
    query, path = np.zeros((len(data), 6, 4), np.int8), np.zeros((len(data), N_ENTITIES), bool)
    query[..., 0], query[..., 2] = int(Kind.Q_LOCATION), MISSING
    for i in range(len(data)):
        types = tuple(int(t) for t in raw["types"][i])
        w = initial_world(types, ev(raw["init"][i]))
        for k, a in ev(raw["actions"][i, :raw["length"][i]]):
            w.apply(k, a)
        x = int(raw["query"][i, 0, 1])
        line = [x, *w.chain(x)]
        path[i, line] = True
        for j, y in enumerate(y for y in line if types[y] in (Type.OBJECT, Type.CONTAINER)):
            query[i, j] = int(Kind.Q_LOCATION), y, w.location(x), w.depth(y)
    data.data["query"] = torch.from_numpy(query)
    return torch.from_numpy(path)


def draw(n, gen, orthogonal):
    g = torch.randn(n, N_ENTITIES, ID_DIM, generator=gen)
    if not orthogonal:
        return g / g.norm(dim=-1, keepdim=True)
    q, r = torch.linalg.qr(g.transpose(1, 2))                  # sign fix makes the basis uniform
    return (q * torch.sign(torch.diagonal(r, dim1=1, dim2=2))[:, None]).transpose(1, 2)


def pick(batch, rows):
    return replace(batch, **{k: getattr(batch, k)[rows] for k in batch.__dataclass_fields__})


@torch.no_grad()
def answer(model, batch, size=250):
    return torch.cat([model(pick(batch, torch.arange(i, min(i + size, len(batch.ids))))).argmax(-1)
                      for i in range(0, len(batch.ids), size)])


def similarity(ids, types, path, place):
    """Largest cosine within the chain, between the right location and the others, and overall."""
    c = ids @ ids.transpose(1, 2)
    c = c.masked_fill(torch.eye(N_ENTITIES, dtype=torch.bool), -1)
    pair = path[:, :, None] & path[:, None]
    mine = torch.nn.functional.one_hot(place, N_ENTITIES).bool()
    others = mine[:, :, None] & (types == Type.LOCATION)[:, None]
    return torch.stack([c.masked_fill(~m, -1).flatten(1).max(1).values for m in (pair, others, torch.ones_like(pair))], 1)


def evaluate(model, batch, target, depth, path, draws, orthogonal):
    gen = torch.Generator().manual_seed(1 + orthogonal)
    right, origin, sims, said = [], [], [], []
    for _ in range(draws):
        b = replace(batch, ids=draw(len(batch.ids), gen, orthogonal))
        a = answer(model, b)
        wrong = (a != target) & (target != MISSING)
        right.append(~wrong[:, 0])
        # Depth of the wrong item nearest to the location; 0 if the queried item is right.
        first = torch.where(wrong, depth, 99).min(1).values
        origin.append(torch.where(wrong[:, 0], first, 0))
        sims.append(similarity(b.ids, b.types, path, target[:, 0]))
        said.append(a[:, 0])
    return (torch.stack(x, 1).numpy() for x in (right, origin, sims, said))


def weighted(value, weight, group):
    """Mean over the whole set and its interval, from a stratified sample of trajectories."""
    est = var = 0.0
    for g in np.unique(group):
        v, w = value[group == g].astype(float), weight[group == g][0]
        est, var = est + w * v.mean(), var + w * w * v.var(ddof=1) / len(v)
    return {"mean": float(est), "ci95": float(1.96 * var ** 0.5), "n": len(value)}


def summary(right, origin, sims, said, target, was_right, weight, group):
    p = right.mean(1)
    draws = right.shape[1]
    stable = lambda m: {"trajectories": int(m.sum()), "probability_right": mean(p[m]), "persistent_error": mean(p[m] <= .05),
                        "unstable": mean((p[m] > .05) & (p[m] < .95)), "resolved": mean(p[m] >= .95)}
    within = weighted(p * (1 - p) * draws / (draws - 1), weight, group)["mean"]
    total = weighted(p, weight, group)["mean"]
    out = {"first_wrong": stable(~was_right), "first_right": stable(was_right),
           "whole_set": {"accuracy": weighted(p, weight, group),
                         "persistent_error": weighted(p <= .05, weight, group),
                         "unstable": weighted((p > .05) & (p < .95), weight, group),
                         "majority_vote": weighted(np.array([np.bincount(s).argmax() for s in said]) == target, weight, group),
                         "share_of_variance_between_trajectories": float(1 - within / (total * (1 - total)))}}
    share = []
    for o in origin:
        e = o[o > 0]
        if len(e) >= 5:
            share.append(np.bincount(e).max() / len(e))
    out["origin_of_errors"] = {"trajectories_with_5_or_more_errors": len(share), "share_at_the_most_common_depth": mean(np.array(share)) if len(share) > 1 else None,
                               "errors_by_depth_of_origin": {int(d): int((origin == d).sum()) for d in np.unique(origin[origin > 0])}}
    some = (right.sum(1) >= 3) & ((~right).sum(1) >= 3)
    if some.sum() > 1:
        gap = np.array([sims[i][~right[i]].mean(0) - sims[i][right[i]].mean(0) for i in np.flatnonzero(some)])
        # Correlation of similarity and error after removing each trajectory's own mean.
        e, s = (~right[some]).astype(float), sims[some]
        e, s = e - e.mean(1, keepdims=True), s - s.mean(1, keepdims=True)
        out["similarity_in_wrong_minus_right_draws"] = {
            k: {"difference": mean(gap[:, j]), "within_correlation": float((e * s[..., j]).sum() / max(1e-12, ((e ** 2).sum() * (s[..., j] ** 2).sum()) ** .5))}
            for j, k in enumerate(("chain", "right_location_against_others", "all"))}
    return out


def main(checkpoint, out, per="150", draws="100", cases="4000"):
    torch.set_num_threads(2)
    per, draws, cases = int(per), int(draws), int(cases)
    saved = torch.load(checkpoint, map_location="cpu", weights_only=False)
    model = ARMS[saved["meta"]["arm"]]().eval()
    model.load_state_dict(saved["model"])
    rng, parts, strata = np.random.default_rng(0), [], {}
    for d in DEPTHS:
        data = Dataset(PATH.format(d))
        path = chains(data)
        gen = torch.Generator().manual_seed(d)
        old_types = data.data["types"]
        before = gen.get_state()
        batch, target, depth = data.batch(torch.arange(cases), gen)          # fixes fact order and slots
        slot = torch.rand(cases, N_ENTITIES, generator=torch.Generator().set_state(before)).argsort(1)
        assert torch.equal(batch.types.gather(1, slot), old_types[:cases].long())
        path = torch.zeros(cases, N_ENTITIES, dtype=torch.bool).scatter_(1, slot, path[:cases])
        ok = (answer(model, batch)[:, 0] == target[:, 0]).numpy()
        strata[d] = {"right": int(ok.sum()), "wrong": int((~ok).sum())}
        for was in (False, True):
            rows = np.flatnonzero(ok == was)
            rows = np.sort(rng.choice(rows, min(per, len(rows)), replace=False))
            if len(rows) > 1:
                r = torch.from_numpy(rows)
                parts.append((pick(batch, r), target[r], depth[r], path[r], d, was, (ok == was).mean(), rows))
    result = {"exploratory": True, "arm": saved["meta"]["arm"], "seed": saved["meta"]["seed"], "step": saved["step"],
              "draws": draws, "base_draw": strata}
    keep = {}
    for name, orthogonal in (("original", False), ("orthogonal", True)):
        got = [tuple(evaluate(model, *part[:4], draws, orthogonal)) for part in parts]
        n = [len(x[7]) for x in parts]
        col = lambda j: np.repeat([x[j] for x in parts], n)
        right, origin, sims, said = (np.concatenate([g[j] for g in got]) for j in range(4))
        target = np.concatenate([x[1][:, 0].numpy() for x in parts])
        d, was, share = col(4), col(5).astype(bool), col(6)
        keep[name] = right
        group = d * 2 + was
        result[name] = {"all": summary(right, origin, sims, said, target, was, share / len(DEPTHS), group),
                        **{str(k): summary(*(x[d == k] for x in (right, origin, sims, said, target, was, share, group))) for k in DEPTHS}}
        if orthogonal:
            gain = right.mean(1) - keep["original"].mean(1)
            result["orthogonal_minus_original"] = {"all": weighted(gain, share / len(DEPTHS), group),
                "first_wrong": mean(gain[~was]), "first_right": mean(gain[was]),
                **{str(k): weighted(gain[d == k], share[d == k], group[d == k]) for k in DEPTHS}}
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    Path(out).write_text(json.dumps(result, indent=1) + "\n")
    np.savez_compressed(Path(out).with_suffix(".npz"), depth=d, first_right=was, row=np.concatenate([x[7] for x in parts]),
                        original=keep["original"], orthogonal=keep["orthogonal"])


if __name__ == "__main__":
    main(*sys.argv[1:])
