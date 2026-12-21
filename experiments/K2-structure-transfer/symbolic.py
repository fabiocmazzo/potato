"""K2 phase-1 data: a symbolic world of who has what and where it is (docs/kindergarten/k2-minimal-design.md).

uv run --group x001 python experiments/K2-structure-transfer/symbolic.py --out data/K2/sym --stories 1000000

Every token is one of 256 reserved ids (4096-4351) that TinyStories never uses. Two matched streams are written:
BIND, where identities persist, and BROKEN, the same stories with the mentions of each entity type permuted
inside the story. Lengths, templates and token counts per story are identical; only the links are lost.
"""
import argparse
import hashlib
import json
import random
from multiprocessing import Pool
from pathlib import Path

import numpy as np

BASE, SIZE = 4096, 256
VERBS = ["HAS", "PUT", "GIVE", "GET", "TAKE", "MOVETO", "MOVEFROM", "LOOK", "MEET", "SEEK", "GO", "WHO", "WHERE",
         "WHAT"]
END, STOP = BASE, BASE + 1                                  # end of story, end of sentence
VERB = {v: BASE + 2 + i for i, v in enumerate(VERBS)}
FIRST = BASE + 16
NAMES = range(FIRST, FIRST + 80)
THINGS = range(FIRST + 80, FIRST + 160)
PLACES = range(FIRST + 160, FIRST + 240)
assert PLACES[-1] < BASE + SIZE

# Argument types of every sentence. N name, O object, P place. The last argument of a question is its answer.
ARGS = {
    "HAS": "NO",        # n has o
    "PUT": "NOP",       # n puts o in p
    "GIVE": "NNO",      # n gives to m the o
    "GET": "NNO",       # m gets from n the o (receiver first)
    "TAKE": "NOP",      # n takes o out of p
    "MOVETO": "NOPP",   # n moves o from p to q
    "MOVEFROM": "NOPP",  # n moves o to q from p (destination first)
    "LOOK": "NO", "MEET": "NN", "SEEK": "NOP", "GO": "NP",     # no effect on the state
    "WHO": "ON", "WHERE": "OP", "WHAT": "NO",
}
QUESTIONS = ("WHO", "WHERE", "WHAT")


def story(rng):
    """One story as a list of (verb, *entities)."""
    names = rng.sample(NAMES, rng.randint(2, 4))
    things = rng.sample(THINGS, rng.randint(2, 4))
    places = rng.sample(PLACES, rng.randint(2, 4))
    held, at, out, asked, moved = {}, {}, [], {}, {}
    other = lambda pool, x: rng.choice([y for y in pool if y != x])

    def event():
        o = rng.choice(things)
        moved[o] = True
        if o in held:
            n = held[o]
            if rng.random() < 0.6:
                m = other(names, n)
                out.append(("GIVE", n, m, o) if rng.random() < 0.5 else ("GET", m, n, o))
                held[o] = m
            else:
                p = rng.choice(places)
                out.append(("PUT", n, o, p))
                del held[o]
                at[o] = p
        else:
            n, p = rng.choice(names), at[o]
            if rng.random() < 0.6:
                q = other(places, p)
                out.append(("MOVETO", n, o, p, q) if rng.random() < 0.5 else ("MOVEFROM", n, o, q, p))
                at[o] = q
            else:
                out.append(("TAKE", n, o, p))
                del at[o]
                held[o] = n

    def distractor():
        kind = rng.choice(("LOOK", "MEET", "SEEK", "GO"))
        if kind == "LOOK":
            out.append(("LOOK", rng.choice(names), rng.choice(things)))
        elif kind == "MEET":
            out.append(("MEET", *rng.sample(names, 2)))
        elif kind == "SEEK":
            o = rng.choice(things)
            out.append(("SEEK", rng.choice(names), o, other(places, at.get(o))))
        else:
            out.append(("GO", rng.choice(names), rng.choice(places)))

    def question():
        single = {}
        for o, n in held.items():
            single.setdefault(n, []).append(o)
        options = {"WHO": [(o, n) for o, n in held.items()], "WHERE": list(at.items()),
                   "WHAT": [(n, os[0]) for n, os in single.items() if len(os) == 1]}
        # the same question is asked again only after its answer changed, so it cannot be copied
        options = {k: [x for x in v if asked.get((k, x[0])) != x[1]] for k, v in options.items()}
        kinds = [k for k, v in options.items() if v]
        if not kinds:
            return
        k = rng.choice(kinds)
        # objects that changed hands or place are asked about more often, so the first mention is a poor guess
        weight = [10 if moved.get(key if k != "WHAT" else ans) else 1 for key, ans in options[k]]
        pick = rng.choices(range(len(weight)), weight)[0]
        if weight[pick] == 1 and rng.random() < 0.3:
            return
        key, ans = options[k][pick]
        # 0-2 misleading mentions right before the question, so no fixed distance back gives the answer
        for _ in range(rng.choices((0, 1, 2), (0.4, 0.3, 0.3))[0]):
            if k == "WHO":
                out.append(("LOOK", other(names, ans), key))
            elif k == "WHERE":
                out.append(("SEEK", rng.choice(names), key, other(places, ans)))
            else:
                out.append(("LOOK", key, other(things, ans)))
        out.append((k, key, ans))
        asked[k, key] = ans

    for o in rng.sample(things, len(things)):
        n = rng.choice(names)
        if rng.random() < 0.5:
            out.append(("HAS", n, o))
            held[o] = n
        else:
            p = rng.choice(places)
            out.append(("PUT", n, o, p))
            at[o] = p
        if rng.random() < 0.2:
            distractor()
    for _ in range(rng.randint(5, 12)):
        r = rng.random()
        event() if r < 0.5 else distractor() if r < 0.6 else question()
    question()
    return out


def broken(st, rng):
    """The same story with the mentions of each type permuted over the story. The entities of one sentence stay
    distinct where the sentence has two of the same type."""
    out = [list(s) for s in st]
    for typ in "NOP":
        slots = [(i, j + 1) for i, s in enumerate(st) for j, a in enumerate(ARGS[s[0]]) if a == typ]
        vals = [out[i][j] for i, j in slots]
        rng.shuffle(vals)
        mate = {}
        for a, b in zip(range(len(slots)), range(1, len(slots))):
            if slots[a][0] == slots[b][0]:
                mate[a], mate[b] = b, a
        bad = [a for a, b in mate.items() if a < b and vals[a] == vals[b]]
        while bad:                           # swap one side of a clash with a random slot where both then hold
            a = bad[-1]
            k = rng.randrange(len(vals))
            if k != mate[a]:
                vals[a], vals[k] = vals[k], vals[a]
                if vals[a] == vals[mate[a]] or (k in mate and vals[k] == vals[mate[k]]):
                    vals[a], vals[k] = vals[k], vals[a]
                    # a clash can also need a detour through a neutral swap
                    if rng.random() < 0.1:
                        vals[a], vals[k] = vals[k], vals[a]
            bad = [a for a, b in mate.items() if a < b and vals[a] == vals[b]]
        for (i, j), v in zip(slots, vals):
            out[i][j] = v
    return [tuple(s) for s in out]


def tokens(st):
    ids = []
    for s in st:
        ids += [VERB[s[0]], *s[1:], STOP]
    return ids + [END]


def shard(job):
    seed, i, n = job
    rng, mix = random.Random(f"{seed}-{i}-bind"), random.Random(f"{seed}-{i}-broken")
    a, b, lengths = [], [], []
    for _ in range(n):
        st = story(rng)
        x = tokens(st)
        a += x
        b += tokens(broken(st, mix))
        lengths.append(len(x))
    return np.array(a, dtype=np.uint16), np.array(b, dtype=np.uint16), np.array(lengths, dtype=np.int64)


def build(out, split, seed, n, size=10_000, workers=8):
    jobs = [(seed, i, min(size, n - i * size)) for i in range((n + size - 1) // size)]
    h, lengths = {"bind": hashlib.sha256(), "broken": hashlib.sha256()}, []
    files = {k: open(out / f"{split}-{k}.bin", "wb") for k in h}
    with Pool(workers) as pool:
        for a, b, ln in pool.imap(shard, jobs):
            for k, x in (("bind", a), ("broken", b)):
                files[k].write(x.tobytes())
                h[k].update(x.tobytes())
            lengths.append(ln)
    for f in files.values():
        f.close()
    lengths = np.concatenate(lengths)
    np.save(out / f"{split}.starts.npy", np.concatenate([[0], np.cumsum(lengths)[:-1]]))
    return {"stories": int(n), "tokens": int(lengths.sum()), "seed": seed, "sha256": {k: v.hexdigest() for k, v in h.items()}}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--stories", type=int, default=1_000_000)
    ap.add_argument("--valid", type=int, default=5_000)
    ap.add_argument("--seed", type=int, default=11)
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    m = {"train": build(out, "train", f"{a.seed}-train", a.stories),
         "valid": build(out, "valid", f"{a.seed}-valid", a.valid)}
    (out / "manifest.json").write_text(json.dumps(m, indent=1))
    print(json.dumps(m, indent=1))


if __name__ == "__main__":
    main()
