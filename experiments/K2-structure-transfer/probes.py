"""K2 measures in TinyStories language: counterfactual binding pairs and name choice in real stories.

uv run --group x001 python experiments/K2-structure-transfer/probes.py --data data/tinystories --out data/K2/probes

Pairs: the two contexts of a pair have the same tokens except two, which trade places; so a model that ignores
who is who scores 50%. Every word of interest is one token. Templates are new: none comes from the feasibility check.
"""
import argparse
import json
import random
import re
from collections import Counter
from pathlib import Path

import numpy as np

NAMES = ("Tom Lily Ben Sam Mia Tim Anna Sue Max Lucy Jack Sara Amy Bob Emma Jane Billy Sally Mark Leo Jill Joe Emily "
         "John Mary Ella Jim Bella Fred Molly Peter Dan").split()
THINGS = "ball doll book hat cup key coin toy shell stone ring flower stick leaf feather spoon bell block scarf whistle pencil crayon lemon".split()
PLACES = "box bag basket drawer jar closet bucket pot chest cupboard".split()
FILLERS = [
    "It was a warm and sunny day.", "A little bird sang a happy song.", "The wind was soft and the sky was blue.",
    "Everyone laughed and had a good time.", "Soon it was time to eat lunch.", "Some dogs ran by and barked.",
    "Then it started to rain a little.", "They heard a funny sound far away.",
]
OPEN = ["One day, {a} and {b} were at home.", "{a} and {b} were good friends.", "{a} and {b} liked to spend time together."]

# {a} {b} names, {x} {y} objects, {p} {q} places. "state" holds the two words that trade places, each exactly once.
# "ask" ends right before the answer.
FAMILIES = {
    "own": {
        "swap": ("x", "y"), "answer": {"a": "x", "b": "y"},
        "state": ["{a} got a new {x}. {b} got a new {y}.", "{a} was holding a {x} and {b} was holding a {y}.",
                  "{b} had a pretty {y}. {a} had a pretty {x}.", "{b} came with a {y}. {a} came with a {x}."],
        "ask": ["{who} looked down at the", "{who} smiled and held up the", "{who} was very proud of the"],
    },
    "give": {
        "swap": ("a", "b"), "answer": {None: "b"},           # {b} ends up with the object
        "state": ["{a} handed the {x} to {b}.", "{b} got the {x} from {a}.", "{a} gave the {x} as a gift to {b}.",
                  "{b} took the {x} from {a}."],
        "ask": ["The {x} was now with", "The person who had the {x} was", "Now the one with the {x} was"],
    },
    "where": {
        "swap": ("p", "q"), "answer": {"x": "p", "y": "q"},
        "state": ["{a} hid the {x} in the {p}. {b} hid the {y} in the {q}.",
                  "The {y} was in the {q}. The {x} was in the {p}.",
                  "{b} left the {y} in the {q}, and {a} left the {x} in the {p}."],
        "ask": ["To find the {what}, they looked in the", "They knew that the {what} was in the", "The {what} was inside the"],
    },
    "move": {
        "swap": ("p", "q"), "answer": {None: "q"},           # the object ends in {q}
        "state": ["{a} moved the {x} from the {p} to the {q}.", "{a} moved the {x} to the {q} from the {p}.",
                  "{b} carried the {x} out of the {p} and into the {q}.",
                  "Into the {q} went the {x} that had been in the {p}."],
        "ask": ["To find the {x}, they looked in the", "They knew that the {x} was now in the", "Now the {x} was inside the"],
    },
}
DISTANCES = (0, 3)                                         # filler sentences between the state and the question


def pair(rng, family, fillers):
    f = FAMILIES[family]
    a, b = rng.sample(NAMES, 2)
    x, y = rng.sample(THINGS, 2)
    p, q = rng.sample(PLACES, 2)
    w = dict(a=a, b=b, x=x, y=y, p=p, q=q)
    key = rng.choice(list(f["answer"]))
    opening, state, ask = rng.choice(OPEN), rng.choice(f["state"]), rng.choice(f["ask"])
    if rng.random() < 0.5:                                 # the order of the names in the opening says nothing
        opening = opening.replace("{a}", "{t}").replace("{b}", "{a}").replace("{t}", "{b}")
    middle = " ".join(rng.sample(FILLERS, fillers))
    i, j = f["swap"]
    out = []
    for v in (w, {**w, i: w[j], j: w[i]}):
        question = ask.format(**v, who=w.get(key, ""), what=w.get(key, ""))
        # the opening is the same in both contexts
        out.append((" ".join(s for s in (opening.format(**w), state.format(**v), middle, question) if s),
                    v[f["answer"][key]]))
    (c1, r1), (c2, r2) = out
    return {"family": family, "fillers": fillers, "contexts": [c1, c2], "answers": [r1, r2]}


def pairs(n, seed):
    rng = random.Random(f"k2-pairs-{seed}")
    rows, seen = [], set()
    for fam in FAMILIES:
        for d in DISTANCES:
            k = 0
            while k < n:
                r = pair(rng, fam, d)
                if frozenset(r["contexts"]) in seen:
                    continue
                seen.add(frozenset(r["contexts"]))
                rows.append({"id": f"{fam}-{d}-{k:04d}", **r})
                k += 1
    return rows


# --- real stories --------------------------------------------------------------------------------------------------

WORD = re.compile(r"[A-Za-z]+")
NOT_NAMES = set("Monday Tuesday Wednesday Thursday Friday Saturday Sunday January February March April May June July August "
                "September October November December Christmas Halloween Easter English Mom Mommy Dad Daddy Mama Papa Mum Mummy "
                "Grandma Grandpa Granny God Santa Mr Mrs Miss Ms Dr TV Earth OK Nana".split())


def name_list(stories, least=20):
    """Words written with a capital in the middle of a sentence, and almost never without it."""
    upper, lower = Counter(), Counter()
    for s in stories:
        for m in WORD.finditer(s):
            w = m.group()
            if w[0].islower():
                lower[w.capitalize()] += 1
            elif re.search(r"[a-z,] $", s[max(0, m.start() - 2):m.start()]):
                upper[w] += 1
    return {w for w, c in upper.items() if c >= least and len(w) > 1 and lower[w] < 0.02 * c and w not in NOT_NAMES}


def natural(stories, tok, names, seed, context=512):
    """One later mention of a name per story: the name must have appeared, and so must at least one other."""
    rng = random.Random(f"k2-natural-{seed}")
    first = {n: tok.encode(" " + n).ids for n in names}
    out = []
    for k, s in enumerate(stories):
        enc = tok.encode(s)
        ids, spans = enc.ids[:context], enc.offsets
        where = [(m.start(), m.group()) for m in WORD.finditer(s) if m.group() in names]
        at = {}                                             # character of a " Name" token -> index
        for i, (c0, c1) in enumerate(spans[:context]):
            at[c0] = i
        options = []
        for j, (c, n) in enumerate(where):
            i = at.get(c - 1, at.get(c))
            if i is None or i == 0 or ids[i] != first[n][0]:
                continue
            before = [m for _, m in where[:j]]
            cands = sorted(set(before))
            if n in cands and len(cands) >= 2 and len({first[m][0] for m in cands}) == len(cands):
                options.append({"story": k, "position": i, "answer": n, "candidates": cands,
                                "last": before[-1], "most": Counter(before).most_common(1)[0][0]})
        if options:
            o = rng.choice(options)
            o["context"] = ids[:o["position"]]
            o["candidate_ids"] = [first[m][0] for m in o["candidates"]]
            o["answer_index"] = o["candidates"].index(o["answer"])
            out.append(o)
    return out


OPENING = 40


def training_openings(data):
    """The first tokens of every training story."""
    tokens = np.memmap(data / "train.bin", dtype=np.uint16, mode="r")
    starts = np.load(data / "train.starts.npy")
    starts = starts[starts + OPENING <= len(tokens)]
    heads = np.stack([tokens[starts + k] for k in range(OPENING)], 1)
    return _Openings(heads)


class _Openings:
    def __init__(self, heads):
        self.rows = {h.tobytes() for h in heads}

    def __contains__(self, ids):
        return np.array(ids, dtype=np.uint16).tobytes() in self.rows


# --- scoring -------------------------------------------------------------------------------------------------------

def last_logprobs(model, contexts, device, batch=64, limit=4096):
    """log p(next token) after each context, over the text vocabulary. model(idx) -> logits."""
    import torch
    order = sorted(range(len(contexts)), key=lambda i: len(contexts[i]))
    out = [None] * len(contexts)
    with torch.no_grad():
        for s in range(0, len(order), batch):
            part = order[s:s + batch]
            length = (max(len(contexts[i]) for i in part) + 31) // 32 * 32
            x = torch.zeros(len(part), length, dtype=torch.long)
            for r, i in enumerate(part):
                x[r, :len(contexts[i])] = torch.tensor(contexts[i])
            with torch.autocast(device.type, torch.bfloat16, enabled=device.type == "cuda"):
                y = model(x.to(device))
            ends = torch.tensor([len(contexts[i]) - 1 for i in part], device=device)
            y = y[torch.arange(len(part), device=device), ends, :limit].float().log_softmax(-1).cpu()
            for r, i in enumerate(part):
                out[i] = y[r]
    return out


def score_pairs(model, rows, tok, device):
    """Binding accuracy (mean of both members; 50% = identity ignored), pair accuracy, margin and mass, per cell."""
    ctx = [tok.encode(c).ids for r in rows for c in r["contexts"]]
    lp = last_logprobs(model, ctx, device)
    cells = {}
    for k, r in enumerate(rows):
        u, v = (tok.encode(" " + w).ids[0] for w in r["answers"])
        m1, m2 = float(lp[2 * k][u] - lp[2 * k][v]), float(lp[2 * k + 1][v] - lp[2 * k + 1][u])
        mass = float(lp[2 * k][[u, v]].exp().sum() + lp[2 * k + 1][[u, v]].exp().sum()) / 2
        cells.setdefault(f"{r['family']}-{r['fillers']}", []).append(
            ((m1 > 0) / 2 + (m2 > 0) / 2, float(m1 > 0 and m2 > 0), (m1 + m2) / 2, mass))
    res = {c: dict(zip(("accuracy", "pair_accuracy", "margin", "mass"), map(float, np.mean(v, 0)))) for c, v in cells.items()}
    res["mean"] = {k: float(np.mean([v[k] for v in res.values()])) for k in ("accuracy", "pair_accuracy", "margin", "mass")}
    return res


def score_natural(model, rows, device):
    """Choice of the right name among those already in the story, and its probability among them. In real stories the
    right name is usually NOT the last one mentioned (a pronoun is used for that one), so "never the last" would
    score well. "balanced" gives equal weight to both cases: "always the last" and "never the last" then get 50%
    with two names."""
    lp = last_logprobs(model, [r["context"] for r in rows], device, batch=32)
    got = np.array([[int(x[r["candidate_ids"]].argmax()) == r["answer_index"],
                     float(x[r["candidate_ids"]].softmax(0)[r["answer_index"]])] for x, r in zip(lp, rows)], dtype=float)
    last = np.array([r["last"] == r["answer"] for r in rows])
    res = {"accuracy": got[:, 0].mean(), "probability": got[:, 1].mean(), "n": len(rows), "n_last": int(last.sum())}
    for k, name in enumerate(("accuracy", "probability")):
        res[f"{name}_last"], res[f"{name}_not_last"] = got[last, k].mean(), got[~last, k].mean()
        res[f"balanced_{name}"] = (res[f"{name}_last"] + res[f"{name}_not_last"]) / 2
    return {k: float(v) for k, v in res.items()}


def main():
    from tokenizers import Tokenizer
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--n", type=int, default=1000, help="pairs per cell")
    ap.add_argument("--seed", type=int, default=21)
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    tok = Tokenizer.from_file(str(Path(a.data) / "tokenizer.json"))
    rows = pairs(a.n, a.seed)
    (out / "pairs.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    text = (Path(a.data) / "TinyStoriesV2-GPT4-valid.txt").read_text(encoding="utf-8")
    stories = [s.strip() for s in text.split("<|endoftext|>") if s.strip()]
    names = name_list(stories)
    (out / "names.json").write_text(json.dumps(sorted(names)))
    items = natural(stories, tok, names, a.seed)
    train = training_openings(Path(a.data))                 # some validation stories are also in the training file
    kept = [r for r in items if tuple(tok.encode(stories[r["story"]]).ids[:OPENING]) not in train]
    print("real stories dropped because they are also in training:", len(items) - len(kept), "of", len(items))
    items = kept
    random.Random(f"k2-keep-{a.seed}").shuffle(items)
    items = items[:5000]
    (out / "natural.jsonl").write_text("".join(json.dumps(r) + "\n" for r in items))
    print(len(rows), "pairs;", len(names), "names;", len(items), "natural items")


if __name__ == "__main__":
    main()
