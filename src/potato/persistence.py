"""Exploratory: paired trajectories in which the queried item never changes place.

Design and predictions: experiments/D000/exploratory/persistence.md. Uses its own random
streams only. Runs on the CPU.

uv run python -m potato.persistence CHECKPOINT OUT.json [CASES_PER_DEPTH]
"""
import json
import sys
from collections import defaultdict
from pathlib import Path
from random import Random

import torch

from .data import ID_DIM, N_INIT, NONE_CLASS, Batch
from .generate import S0, candidates, initial_state, items_of
from .models import ARMS
from .world import INIT_KIND, NONE, Kind, Type

COUNTS = (0, 2, 4, 8, 12, 16)
MAX_EVENTS = COUNTS[-1]
CONDITIONS = ("P1", "P2", "P3", "P4", "P5")
MANIPULATIONS = (Kind.TAKE, Kind.DROP, Kind.GIVE, Kind.INSERT, Kind.REMOVE)
RELATIONS = ("direct", "related", "same place", "independent")


def relation(w, x, args):
    """How an event touches x, judged before the event happens."""
    chain = w.chain(x)
    if x in args:
        return "direct"
    if any(a in chain[:-1] or x in w.chain(a) for a in args):
        return "related"
    return "same place" if chain[-1] in args else "independent"


def item_of(kind, args):
    return args[2 if kind == Kind.GIVE else 1]


def events(condition, rng, w, by, x, free):
    """MAX_EVENTS events that leave the location of x alone, or None if that is impossible."""
    w, out = w.copy(), []
    pool = {k: candidates(k, by) for k in (Kind.OBSERVE, *MANIPULATIONS)}
    while len(out) < MAX_EVENTS:
        if condition == "P1":
            groups = defaultdict(list)
            for args in pool[Kind.OBSERVE]:
                groups[relation(w, x, args)].append((Kind.OBSERVE, args))
            ev = rng.choice(groups[rng.choice(sorted(groups))])
        elif condition == "P2" or (condition == "P3" and len(out) % 3 == 1):
            ev = Kind.MOVE, (free, rng.choice([l for l in by[Type.LOCATION] if l != w.parent[free]]))
        elif condition == "P3":
            if len(out) % 3 == 2:
                ev = Kind.DROP, (free, carried)
            else:
                # taking an item adds one level to everything inside it
                loose = [i for i in items_of(by) if w.parent[i] == w.parent[free] and relation(w, x, (i,)) == "independent"
                         and all(w.depth(j) < S0.max_depth for j in items_of(by) if w.inside(j, i))]
                if not loose:
                    return None
                carried = rng.choice(loose)
                ev = Kind.TAKE, (free, carried)
        else:
            groups = defaultdict(list)
            for kind in MANIPULATIONS:
                for args in pool[kind]:
                    if item_of(kind, args) != x:
                        continue
                    broken = sum(not ok for ok in w.conditions(kind, args))
                    if broken == (1 if condition == "P4" else 0):
                        after = w.copy()
                        after.apply(kind, args)
                        if after.max_depth() <= S0.max_depth:
                            groups[kind].append((kind, args))
            if not groups:
                return None
            ev = rng.choice(groups[rng.choice(sorted(groups))])
        before = w.location(x), w.parent[x]
        ok = w.apply(*ev)
        assert w.location(x) == before[0]
        assert ok == (condition != "P4")
        assert (w.parent[x] != before[1]) == (condition == "P5")
        out.append(ev)
    return out


def base_case(seed, depth):
    """One initial state and query for which all conditions exist, with their events."""
    rng = Random(f"diagnostic-persistence/{depth}/{seed}")
    while True:
        w, by = initial_state(rng, S0)
        xs = [i for i in items_of(by) if w.depth(i) == depth]
        if not xs:
            continue
        x = rng.choice(xs)
        free = [a for a in by[Type.AGENT] if a not in w.chain(x) and a not in w.parent]
        if not free or not any(w.parent[a] == w.location(x) for a in by[Type.AGENT]):
            continue
        agent = rng.choice(free)
        sequences = {c: events(c, rng, w, by, x, agent) for c in CONDITIONS}
        if any(s is None for s in sequences.values()):
            continue
        facts = [(INIT_KIND[w.types[p]], (i, p)) for i, p in enumerate(w.parent) if p != NONE]
        rng.shuffle(facts)
        return {"world": w, "x": x, "depth": depth, "facts": facts, "events": sequences}


def as_batch(cases, condition, ids):
    pad = lambda a: [*a, *[-1] * (3 - len(a))]
    rows = [c["facts"] + c["events"][condition] for c in cases]
    b = len(cases)
    return Batch(ids, torch.tensor([list(map(int, c["world"].types)) for c in cases]),
                 torch.tensor([[int(k) for k, _ in r] for r in rows]),
                 torch.tensor([[pad(a) for _, a in r] for r in rows]),
                 torch.full((b,), N_INIT + MAX_EVENTS), torch.full((b, 1), int(Kind.Q_LOCATION)),
                 torch.tensor([[c["x"]] for c in cases]))


@torch.no_grad()
def trace(model, batch):
    """Answers after each number of events in COUNTS, and how the queried slot changed at each event."""
    gates = []
    hook = model.gate.register_forward_hook(lambda m, i, o: gates.append(torch.sigmoid(o)))
    rows = torch.arange(len(batch.ids))
    x = batch.q_arg[:, 0]
    ent = model.io.entities(batch)
    e, role = model.io.encode(batch.kind, batch.args, ent), model.roles(batch.args, ent.shape[1])
    z = torch.tanh(model.ask(model.io.queries(batch, ent)))
    h, live = model.norm(model.init(ent)), torch.ones(len(rows), 1, 1, dtype=torch.bool)
    prob, slots = {}, []
    for t in range(N_INIT + MAX_EVENTS + 1):
        if t >= N_INIT:
            slots.append(h[rows, x])
            if t - N_INIT in COUNTS:
                logits = model.io.answer(model.read(z, torch.cat([h, ent], -1)), batch)
                prob[t - N_INIT] = torch.softmax(logits[:, 0], -1)
        if t < N_INIT + MAX_EVENTS:
            h = model.step(h, e[:, t], role[:, t], ent, live)
    hook.remove()
    slots = torch.stack(slots, 1)                                                  # B, 1 + MAX_EVENTS, d
    change = (slots[:, 1:] - slots[:, :-1]).norm(dim=-1) / slots[:, :-1].norm(dim=-1)
    gate = torch.stack([g[rows, x] for g in gates[N_INIT:]], 1)                    # B, MAX_EVENTS, d
    return prob, torch.cosine_similarity(slots, slots[:, :1], dim=-1), change, gate


def mean(v):
    """Mean and half-width of a 95% normal interval."""
    v = torch.as_tensor(v, dtype=torch.float)
    if len(v) < 2:
        return None
    return {"mean": round(v.mean().item(), 4), "ci95": round(1.96 * v.std().item() / len(v) ** 0.5, 4), "n": len(v)}


def analyse(model, cases, size=250):
    out = {"conditions": {}, "events_by_relation": {}, "initial_state": {}}
    gen = torch.Generator().manual_seed(0)
    ids = torch.randn(len(cases), len(cases[0]["world"].types), ID_DIM, generator=gen)
    ids = ids / ids.norm(dim=-1, keepdim=True)                                     # the same in every condition
    truth = torch.tensor([c["world"].location(c["x"]) for c in cases])
    depth = torch.tensor([c["depth"] for c in cases])
    x = torch.tensor([c["x"] for c in cases])
    start = None
    for cond in CONDITIONS:
        parts = [trace(model, as_batch(cases[i:i + size], cond, ids[i:i + size])) for i in range(0, len(cases), size)]
        prob = {n: torch.cat([p[0][n] for p in parts]) for n in COUNTS}
        cos, change, gate = (torch.cat([p[k] for p in parts]) for k in (1, 2, 3))
        if start is None:
            start = prob[0]
        assert torch.allclose(prob[0], start, atol=1e-5)                           # all conditions share P0
        right0 = (prob[0].argmax(-1) == truth).float()
        table = {}
        for n in COUNTS:
            said = prob[n].argmax(-1)
            right = said == truth
            gain = right.float() - right0
            row = {"accuracy": mean(right), "accuracy_minus_P0": mean(gain),
                   "p_correct": mean(prob[n][torch.arange(len(x)), truth]), "cosine_to_initial": mean(cos[:, n]),
                   "cosine_when_right": mean(cos[right, n]), "cosine_when_wrong": mean(cos[~right, n]),
                   "accuracy_by_initial_depth": {d: mean(right[depth == d]) for d in (1, 2, 3)},
                   "answers_none": mean(said == NONE_CLASS)}
            if cond in ("P2", "P3"):
                dest = torch.tensor([next((a[1] for k, a in reversed(c["events"][cond][:n]) if k == Kind.MOVE), -1)
                                     for c in cases])
                apart = (dest >= 0) & (dest != truth)
                row["accuracy_last_move_elsewhere"] = mean(right[apart])
                row["accuracy_last_move_same_place"] = mean(right[dest == truth])
                row["answers_last_move_when_wrong_place"] = mean((said == dest)[apart])
                row["share_of_errors_on_last_move"] = mean((said == dest)[apart & ~right])     # 1/3 if spread evenly
            table[n] = row
        out["conditions"][cond] = table

        groups = defaultdict(list)
        for i, c in enumerate(cases):
            w = c["world"].copy()
            for t, (k, a) in enumerate(c["events"][cond]):
                groups[relation(w, c["x"], a)].append((i, t))
                w.apply(k, a)
        stats = {}
        for name in RELATIONS:
            if name in groups:
                i, t = torch.tensor(groups[name]).T
                g = gate[i, t]
                q = torch.quantile(g.flatten()[:: max(1, g.numel() // 1_000_000)], torch.tensor([.05, .25, .5, .75, .95]))
                stats[name] = {"events": len(i), "relative_update": mean(change[i, t]), "gate_mean": mean(g.mean(-1)),
                               "gate_quantiles_5_25_50_75_95": [round(v, 4) for v in q.tolist()],
                               "gate_share_above_half": round((g > 0.5).float().mean().item(), 4)}
        out["events_by_relation"][cond] = stats

    right = start.argmax(-1) == truth
    own = torch.tensor([next(t for t, (_, a) in enumerate(c["facts"]) if a[0] == c["x"]) for c in cases])
    above = [[next(t for t, (_, a) in enumerate(c["facts"]) if a[0] == y)
              for y in [c["x"], *c["world"].chain(c["x"])[:-1]]] for c in cases]
    last = torch.tensor([max(p) for p in above])
    ordered = torch.tensor([p == sorted(p, reverse=True) for p in above])
    out["initial_state"] = {
        "accuracy_P0_by_depth": {d: mean(right[depth == d]) for d in (1, 2, 3)},
        "by_position_of_own_fact": {p: mean(right[own == p]) for p in range(N_INIT)},
        "by_position_of_last_needed_fact": {p: mean(right[last == p]) for p in range(N_INIT)},
        "by_depth_and_position_of_own_fact": {d: {f"{a}-{b}": mean(right[(depth == d) & (own >= a) & (own <= b)])
                                                  for a, b in ((0, 2), (3, 6), (7, 9))} for d in (1, 2, 3)},
        "holder_facts_before_item_facts": {d: {"yes": mean(right[(depth == d) & ordered]),
                                               "no": mean(right[(depth == d) & ~ordered])} for d in (2, 3)}}
    return out


def main(checkpoint, out, per_depth="1000"):
    torch.set_num_threads(2)
    saved = torch.load(checkpoint, map_location="cpu", weights_only=False)
    model = ARMS[saved["meta"]["arm"]]()
    model.load_state_dict(saved["model"])
    model.eval()
    cases = [base_case(i, d) for d in (1, 2, 3) for i in range(int(per_depth))]
    result = {"exploratory": True, "arm": saved["meta"]["arm"], "seed": saved["meta"]["seed"], "step": saved["step"],
              "cases": len(cases), **analyse(model, cases)}
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    Path(out).write_text(json.dumps(result, indent=1) + "\n")


if __name__ == "__main__":
    main(*sys.argv[1:])
