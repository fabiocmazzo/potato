"""Direct name-identity probe for K1 (docs/kindergarten/k1-pilot-6m.md). Reads saved checkpoints; trains nothing.

uv run python experiments/K1-acquisition-order/binding.py --data data/K1/pilot-g3 --runs runs/K1-pilot/pilot-g3/N-*

Writes binding.jsonl in each run folder: one line per checkpoint.
"""
import argparse
import copy
import json
import random
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).parent))
import checker as ch  # noqa: E402
from generate import CONTEXT, Probe, _context, render  # noqa: E402
from world import ACTIONS, DEFAULT, ELIGIBLE, FLIP, KINDS, other_outcome  # noqa: E402

SETS = ["BK", "BQ", "BM"]
# "an" kinds are left out so that a kind swap changes exactly two tokens
EXTRAS = [k for k in KINDS if k not in ELIGIBLE and k[0] not in "aeiou"]


def build_pair(rng, kind):
    a = rng.choice(ELIGIBLE)
    p = Probe(rng, a)
    marked = kind == "BM"
    if rng.random() < 0.5:
        p.event(0, None)
    if kind == "BK":
        act = rng.choice(list(ACTIONS))
        u, v = ACTIONS[act]["outcomes"]
        k1 = rng.choice([k for k in EXTRAS if DEFAULT[k][act] == u])
        k2 = rng.choice([k for k in EXTRAS if DEFAULT[k][act] == v])
        if rng.random() < 0.5:
            k1, k2 = k2, k1
        i, j = p.add(k1), p.add(k2)
        p.distractors(rng.choice([0, 0, 1]))
        target = p.event(i, act)
        one = p.skeleton()
        two = copy.deepcopy(one)
        two["inds"][i]["kind"], two["inds"][j]["kind"] = k2, k1
        want = [DEFAULT[k1][act], DEFAULT[k2][act]]
    else:
        act = FLIP[a]
        base = DEFAULT[a][act]
        b = a if marked else rng.choice([k for k in EXTRAS if DEFAULT[k][act] != base])
        i = p.add(b)
        p.distractors(rng.choice([0, 0, 1]))
        target = p.event(0, act)
        one = p.skeleton()
        two = copy.deepcopy(one)
        two["body"][target]["ind"] = i
        want = [other_outcome(act, base), None] if marked else [base, DEFAULT[b][act]]
    s1, s2 = (render(s, marked, set(), stop_at=target) for s in (one, two))
    state = rng.getstate()
    c1 = _context(rng, s1)
    rng.setstate(state)
    c2 = _context(rng, s2)
    first = want[0]
    return {"type": kind, "kind": a, "action": act, "contexts": [" ".join(c1), " ".join(c2)], "want": want,
            "first": first, "second": other_outcome(act, first)}


def build(seed, n=1000):
    rng = random.Random(f"{seed}-binding")
    out = []
    for kind in SETS:
        m = 0
        while m < n:
            r = build_pair(rng, kind)
            if len(r["contexts"][0].split()) <= CONTEXT:
                out.append({**r, "id": f"{kind}-{m:04d}"})
                m += 1
    return out


def check(pairs):
    """Answers recomputed from the text with the checker's own rules, plus the minimality of each pair."""
    for r in pairs:
        c1, c2 = (c.split() for c in r["contexts"])
        assert len(c1) == len(c2), r["id"]
        diff = [(x, y) for x, y in zip(c1, c2) if x != y]
        assert len(diff) == 2, (r["id"], diff)          # two kind words, or the acting name twice
        for c, want in zip((c1, c2), r["want"]):
            st = ch.parse_story(ch.split_stories(c)[-1], cut=True)
            kind = st["names"][c[-1]]
            default = ch.DEFAULTS[kind][list(ch.PAIRS).index(r["action"])]
            if r["type"] == "BM":
                assert kind == r["kind"] and (want is None or want != default), r["id"]
            else:
                assert want == default, (r["id"], want, default)


@torch.no_grad()
def evaluate(model, pairs, idx, device):
    from train import last_logits
    rows = torch.arange(len(pairs))
    a = torch.tensor([idx[r["first"]] for r in pairs])
    b = torch.tensor([idx[r["second"]] for r in pairs])
    p = []
    for m in (0, 1):
        lp = last_logits(model, [[idx[t] for t in r["contexts"][m].split()] for r in pairs], device)
        p.append(torch.sigmoid(lp[rows, a] - lp[rows, b]))       # P(first member's correct outcome)
    out = {}
    for kind in SETS:
        s = torch.tensor([r["type"] == kind for r in pairs])
        p1, p2 = p[0][s], p[1][s]
        d = {"p_first": float(p1.mean()), "p_second": float(p2.mean()), "index_pp": float((p1 - p2).mean() * 100)}
        if kind != "BM":
            d["pair_accuracy"] = float(((p1 > 0.5) & (p2 < 0.5)).float().mean())
            d["accuracy"] = float(((p1 > 0.5).float() + (p2 < 0.5).float()).mean() / 2)
        out[kind] = d
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--probe_seed", type=int, default=3)
    a = ap.parse_args()
    from model import GPT
    vocab = (Path(a.data) / "vocab.txt").read_text().split("\n")[:-1]
    idx = {w: i for i, w in enumerate(vocab)}
    pairs = build(a.probe_seed)
    check(pairs)
    device = torch.device("cuda")
    model = GPT(len(vocab), context=CONTEXT).to(device).eval()
    for run in map(Path, a.runs):
        if not (run / "done.json").exists():
            continue
        rows = []
        for f in run.glob("*.pt"):
            if f.stem.startswith("optimizer"):
                continue
            z = torch.load(f, map_location=device, weights_only=False)
            model.load_state_dict(z["model"])
            rows.append({"mark": f.stem, "step": z["step"], **evaluate(model, pairs, idx, device)})
        rows.sort(key=lambda r: r["step"])
        (run / "binding.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
        print(run.name, "BK", " ".join(f"{100 * r['BK']['pair_accuracy']:.0f}" for r in rows), flush=True)


if __name__ == "__main__":
    main()
