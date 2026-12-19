"""Audit of the ENGLISH stream, CPU only. Every gate must pass before any ENGLISH training.

uv run --group x001 python experiments/K2E-structure-transfer/audit_english.py --out results/K2E/audit-english
"""
import argparse
import hashlib
import json
import random
import re
import sys
from collections import Counter
from multiprocessing import Pool
from pathlib import Path

import numpy as np

import english
import english_checker as ec

ROOT = english.ROOT
import symbolic_checker as ck  # noqa: E402  (K2; its folder is on the path through english.py)
from probe_checker import ASKS, RULES  # noqa: E402
from probes import NAMES, PLACES, THINGS  # noqa: E402

TYPE = {**{w: "N" for w in NAMES}, **{w: "O" for w in THINGS}, **{w: "P" for w in PLACES}}
PROBE_FORMS = [re.compile(p.rstrip("$")) for p, _ in RULES + ASKS]
WIDTH = 5


def grams(text):
    """Sequences of five words inside a sentence, with every entity replaced by its type."""
    out = set()
    for s in re.split(r"[.?!]", text):
        w = [TYPE.get(x, x.lower()) for x in re.findall(r"[A-Za-z]+", s)]
        out |= {tuple(w[i:i + WIDTH]) for i in range(len(w) - WIDTH + 1)}
    return out


def setup(data, sym, tokenizer):
    global ENG, AT
    english.setup(sym, "train", tokenizer)
    ENG = np.memmap(Path(data) / "train.bin", dtype=np.uint16, mode="r")
    AT = np.append(np.load(Path(data) / "train.starts.npy"), len(ENG))


def story(k):
    return english.TOK.decode(ENG[AT[k]:AT[k + 1] - 1].tolist())


def scan(job):
    c, errors, seen = Counter(), [], set()
    for k in range(*job):
        text = story(k)
        try:
            got = ec.parse(text)
            want = ck.parse(english.BIND[english.STARTS[k]:english.STARTS[k + 1]].tolist())
            for v, _, said, true in ck.follow(got):
                c[v] += 1
                if said != true:
                    errors.append((k, v))
        except ValueError as e:
            errors.append((k, str(e)))
            continue
        pairs = {(e, w) for (_, _, a), (_, _, b) in zip(want, got) for e, w in zip(a, b)}
        c["not the same story"] += not ([v for v, _, _ in got] == [v for v, _, _ in want]
                                        and len(pairs) == len({e for e, _ in pairs}) == len({w for _, w in pairs})
                                        and all(ck.kind(e) == TYPE[w] for e, w in pairs))
        words = [w for w in re.findall(r"[A-Za-z]+", text) if w in TYPE]
        c["mentions in another order"] += any([w for w in words if TYPE[w] == t]
                                              != [w for _, _, a in got for w in a if TYPE[w] == t] for t in "NOP")
        c["probe form"] += any(p.search(text) for p in PROBE_FORMS)
        c["end of story"] += ENG[AT[k + 1] - 1] != english.TOK.token_to_id(english.END_TEXT)
        if k % 20 == 0:
            ids, qs = ec.questions(text, english.TOK)
            c["positions checked"] += len(qs)
            answers = [a[-1] for v, _, a in got if v in ("WHO", "WHERE", "WHAT")]
            c["bad position"] += ids != ENG[AT[k]:AT[k + 1] - 1].tolist()
            c["bad position"] += sum(i is None or english.TOK.decode([ids[i]]).strip() != w for (_, i), w in zip(qs, answers))
            seen |= grams(text)
    return c, errors, seen


def injected(n=3000):
    """One entity of one sentence that fixes or reports the state is replaced by another of the story."""
    rng, caught, tried = random.Random("english-inject"), 0, 0
    spot = {"WHO": 1, "WHERE": 1, "WHAT": 1, "GIVE": 0, "GET": 1, "TAKE": 2, "MOVETO": 2, "MOVEFROM": 3}
    for k in rng.sample(range(len(AT) - 1), n):
        parts = ec.CUT.split(story(k))
        sents = ec.parse(" ".join(parts))
        options = [i for i, (v, _, _) in enumerate(sents) if v in spot]
        if not options:
            continue
        i = rng.choice(options)
        v, _, a = sents[i]
        old = a[spot[v]]
        others = [w for w in TYPE if TYPE[w] == TYPE[old] and w not in a]
        parts[i + 1] = re.sub(rf"\b{old}\b", rng.choice(others), parts[i + 1])
        tried += 1
        try:
            caught += any(s != t for _, _, s, t in ck.follow(ec.parse(" ".join(parts))))
        except ValueError:
            caught += 1
    return caught, tried


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--data", default=str(ROOT / "data/K2E/english"))
    a = ap.parse_args()
    sym, tokenizer = str(ROOT / "data/K2/sym"), str(ROOT / "data/tinystories/tokenizer.json")
    out, gates = Path(a.out), {}
    out.mkdir(parents=True, exist_ok=True)

    def gate(name, ok, **numbers):
        gates[name] = {"pass": bool(ok), **numbers}
        print(f"{name:42} {'PASS' if ok else 'FAIL'}  {json.dumps(numbers)[:500]}", flush=True)

    setup(a.data, sym, tokenizer)
    n, size, c, errors, seen = len(AT) - 1, 2500, Counter(), [], set()
    with Pool(8, setup, (a.data, sym, tokenizer)) as pool:
        for x, e, g in pool.imap_unordered(scan, [(i, min(n, i + size)) for i in range(0, n, size)]):
            c.update(x)
            errors += e
            seen |= g
    caught, tried = injected()
    gate("E1 stories are consistent", not errors and caught == tried > 2500, stories=n, errors=len(errors), first=errors[:3],
         injected=tried, caught=caught, questions={v: c[v] for v in ("WHO", "WHERE", "WHAT")})
    gate("E2 same stories as BIND", n == len(english.STARTS) - 1 and c["not the same story"] == 0 and c["mentions in another order"] == 0,
         different=c["not the same story"], another_order=c["mentions in another order"])
    shared = seen & set().union(*(grams(x) for r in map(json.loads, open(ROOT / "data/K2/probes/pairs.jsonl")) for x in r["contexts"]))
    gate("E3 no sentence form of the probes", c["probe form"] == 0 and not shared, stories_with_a_probe_form=c["probe form"],
         shared_five_word_forms=[" ".join(g) for g in sorted(shared)])
    single = all(len(english.TOK.encode(" " + w).ids) == 1 for w in TYPE)
    gate("E4 tokens and answer positions", single and c["bad position"] == 0 and c["end of story"] == 0 and ENG.max() < 4096,
         answers_checked=c["positions checked"], bad=c["bad position"], largest_id=int(ENG.max()))
    m = json.loads((Path(a.data) / "manifest.json").read_text())
    x, _ = english.shard((m["train"]["seed"], 0, 5000))
    digest = hashlib.sha256((Path(a.data) / "train.bin").read_bytes()).hexdigest()
    gate("E5 reproducible", np.array_equal(x, ENG[:len(x)]) and digest == m["train"]["sha256"], sha256=digest)
    ok = all(g["pass"] for g in gates.values())
    (out / "audit.json").write_text(json.dumps({"pass": ok, "gates": gates}, indent=1))
    (out / "examples.txt").write_text("\n\n".join(story(k) for k in range(20)) + "\n")
    print("AUDIT", "PASS" if ok else "FAIL")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
