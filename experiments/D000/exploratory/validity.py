"""Exploratory: does the model reject valid actions with a deep result? See validity.md.

uv run python experiments/D000/exploratory/validity.py CHECKPOINT OUT.json [WORLDS]
"""
import json
import sys
from pathlib import Path
from random import Random

import numpy as np
import torch

from potato.data import MISSING, NONE_CLASS, Dataset
from potato.generate import INIT_KIND
from potato.models import ARMS
from potato.persistence import mean
from potato.world import NONE, Kind, Type, World

COUNTS = {Type.AGENT: 2, Type.OBJECT: 2, Type.CONTAINER: 6, Type.LOCATION: 4}
CELLS = ([("INSERT", dc, h) for h in (0, 1) for dc in range(1, 6 - h)] + [("REMOVE", dc, 0) for dc in range(1, 6)]
         + [("TAKE", 0, h) for h in range(4)])
TIMES = {"main": (8, 0), "before 0": (0, 0), "before 4": (4, 0), "before 15": (15, 0), "after 7": (8, 7)}


def world(rng, kind, dc, h):
    """A world in which the attempt is valid. Returns it with the attempt and the spare location."""
    types = [t for t, n in COUNTS.items() for _ in range(n)]
    rng.shuffle(types)
    by = {t: [i for i, u in enumerate(types) if u == t] for t in Type}
    for v in by.values():
        rng.shuffle(v)
    w, (a, b), (here, there) = World(types, [NONE] * len(types)), by[Type.AGENT], by[Type.LOCATION][:2]
    w.parent[a] = w.parent[b] = here
    boxes, objects = list(by[Type.CONTAINER]), list(by[Type.OBJECT])
    line = [boxes.pop() for _ in range(dc)]                     # line[-1] is c, at depth dc
    for up, box in zip([here, *line], line):
        w.parent[box] = up
    x = boxes.pop()
    w.parent[x] = {"INSERT": a, "REMOVE": line[-1] if line else None, "TAKE": here}[kind]
    top = x
    for level in range(h):                                      # contents of x; the last one may be an object
        y = objects.pop() if level == h - 1 and rng.random() < .5 else boxes.pop()
        w.parent[y], top = top, y
    free = []
    for y in rng.sample(boxes + objects, len(boxes + objects)):
        up = [f for f in free if types[f] == Type.CONTAINER and w.depth(f) < 3]
        w.parent[y] = rng.choice(up) if up and rng.random() < .5 else rng.choice([*by[Type.LOCATION], b])
        free.append(y)
    k = Kind[kind]
    args = (a, x) if kind == "TAKE" else (a, x, line[-1])
    assert all(w.conditions(k, args))
    return w, k, args, b, there, top


def versions(w, k, args, b, there):
    a, x = args[:2]
    place = w.copy()
    place.parent[a] = there
    out = {"valid": w, "place": place}
    if k == Kind.INSERT:
        out["holder"] = w.copy()
        out["holder"].parent[x] = b
    for name, v in out.items():
        assert sum(not ok for ok in v.conditions(k, args)) == (name != "valid")
    return out


def looks(rng, types, n):
    agents = [i for i, t in enumerate(types) if t == Type.AGENT]
    out = []
    for _ in range(n):
        a = rng.choice(agents)
        out.append((Kind.OBSERVE, (a, rng.choice([i for i in range(len(types)) if i != a]))))
    return out


def ask(w, x, c, top):
    q = [(Kind.Q_LOCATION, x), (Kind.Q_CONTAINER, x), (Kind.Q_HOLDER, x), (Kind.Q_LOCATION, x if c is None else c), (Kind.Q_LOCATION, top)]
    return [(int(k), i, NONE_CLASS if (a := w.answer(k, i)) == NONE else a, w.depth(i)) for k, i in q]


class Cases(Dataset):
    """Cases held in memory, read through the same code as the real sets."""
    def __init__(self, rows):
        longest = max(len(r[2]) for r in rows)
        pad = lambda k, a: (int(k), *a, *(-1,) * (3 - len(a)))
        act = np.full((len(rows), longest, 4), -1, np.int8)
        for i, r in enumerate(rows):
            for t, e in enumerate(r[2]):
                act[i, t] = pad(*e)
        self.device = "cpu"
        self.data = {"types": torch.tensor([[int(t) for t in r[0].types] for r in rows], dtype=torch.int8),
                     "init": torch.tensor([[pad(INIT_KIND[r[0].types[p]], (i, p)) for i, p in enumerate(r[0].parent) if p != NONE]
                                           for r in rows], dtype=torch.int8),
                     "actions": torch.from_numpy(act), "length": torch.tensor([len(r[2]) for r in rows], dtype=torch.int16),
                     "query": torch.tensor([r[3] for r in rows], dtype=torch.int8)}


@torch.no_grad()
def answers(model, data, size=300):
    """Answers in the original entity numbers."""
    gen, out = torch.Generator().manual_seed(0), []
    for i in range(0, len(data), size):
        index = torch.arange(i, min(i + size, len(data)))
        before = gen.get_state()
        batch, target, _ = data.batch(index, gen)
        slot = torch.rand(len(index), NONE_CLASS, generator=torch.Generator().set_state(before)).argsort(1)
        back = torch.cat([slot.argsort(1), torch.full((len(index), 1), NONE_CLASS)], 1)
        assert torch.equal(back.gather(1, target), data.data["query"][index][..., 2].long())
        out.append(back.gather(1, model(batch).argmax(-1)))
    return torch.cat(out).numpy()


def outcome(said, old, new):
    """Container and holder of x together: new state, old state or neither."""
    s, o, n = said[:, 1:3], old[:, 1:3], new[:, 1:3]
    return (s == n).all(1), (s == o).all(1)


def main(checkpoint, out, worlds="200"):
    torch.set_num_threads(2)
    saved = torch.load(checkpoint, map_location="cpu", weights_only=False)
    model = ARMS[saved["meta"]["arm"]]().eval()
    model.load_state_dict(saved["model"])
    rows, where = [], []
    for kind, dc, h in CELLS:
        for n in range(int(worlds)):
            rng = Random(f"exploratory-validity/{kind}/{dc}/{h}/{n}")
            w, k, args, b, there, top = world(rng, kind, dc, h)
            c = args[2] if len(args) == 3 else None
            goal = w.copy()
            assert goal.apply(k, args)
            for name, v in versions(w, k, args, b, there).items():
                after = v.copy()
                after.apply(k, args)
                forced = v.copy()
                forced.force(k, args)                       # what accepting the attempt would look like
                for time, (pre, post) in TIMES.items():
                    r = Random(f"{kind}/{dc}/{h}/{n}/{time}")        # same fillers in every version
                    first, last = looks(r, w.types, pre), looks(r, w.types, post)
                    key = (kind, dc, h, n, name, time)
                    old, new = ask(v, args[1], c, top), ask(forced, args[1], c, top)
                    rows.append((v, first, old)), where.append((*key, "before", old, new))
                    rows.append((v, [*first, (k, args), *last], ask(after, args[1], c, top)))
                    where.append((*key, "after", old, new))
                    if time == "main":
                        leave = (Kind.MOVE, (args[0], there if v.parent[args[0]] != there else w.location(args[0])))
                        end, taken = after.copy(), forced.copy()
                        end.apply(*leave), taken.apply(*leave)
                        stay = v.copy()
                        stay.apply(*leave)
                        rows.append((v, [*first, (k, args), leave], ask(end, args[1], c, top)))
                        where.append((*key, "moved away", ask(stay, args[1], c, top), ask(taken, args[1], c, top)))
                        if name == "valid":
                            rows.append((goal, [*first, *looks(r, w.types, 1)], ask(goal, args[1], c, top)))
                            where.append((*key, "given", old, new))
    data = Cases([(w, None, acts, q) for w, acts, q in rows])
    said = answers(model, data)
    truth = data.data["query"][..., 2].numpy()
    index = {}
    for i, r in enumerate(where):
        index.setdefault((*r[:3], *r[4:7]), []).append(i)
    old, new = (np.array([[q[2] for q in r[j]] for r in where]) for j in (7, 8))
    rate, result = lambda v: mean(v) if len(v) > 1 else None, {}
    for (kind, dc, h, name, time, stage), i in index.items():
        if stage == "before":
            continue
        i = np.array(i)
        cell = result.setdefault(f"{kind} dc={dc} h={h}", {"deepest_result": (dc + 1 if kind == "INSERT" else 2) + h,
                                                          "deepest_before": max(dc + (kind == "REMOVE"), (2 if kind == "INSERT" else 1 if kind == "TAKE" else 0) + h)})
        right = said[i] == truth[i]
        line = {"location_x": rate(right[:, 0]), "location_c": rate(right[:, 3]), "location_deepest": rate(right[:, 4])}
        if stage != "given":
            p = np.array(index[kind, dc, h, name, time, "before"])
            known = (said[p] == truth[p])[:, :4].all(1)
            yes, no = outcome(said[i], old[i], new[i])
            line |= {"accepted": rate(yes), "rejected": rate(no), "neither": rate(~yes & ~no), "error_before": rate(~known),
                     "known_before": {"n": int(known.sum()), "accepted": rate(yes[known]), "rejected": rate(no[known]), "neither": rate((~yes & ~no)[known])},
                     "wrong_before": {"n": int((~known).sum()), "accepted": rate(yes[~known]), "rejected": rate(no[~known])}}
            if stage == "moved away":
                line["location_x_as_if_rejected"] = rate((said[i, 0] == old[i, 0]) & (old[i, 0] != new[i, 0]))
        else:
            line["container_and_holder"] = rate(right[:, 1] & right[:, 2])
        cell.setdefault(name, {})[time if stage == "after" else stage] = line
    final = {"exploratory": True, "arm": saved["meta"]["arm"], "seed": saved["meta"]["seed"], "step": saved["step"],
             "worlds_per_cell": int(worlds), "cells": result}
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    Path(out).write_text(json.dumps(final, indent=1) + "\n")


if __name__ == "__main__":
    main(*sys.argv[1:])
