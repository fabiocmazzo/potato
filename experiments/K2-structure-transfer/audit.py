"""K2 audit, CPU only. Every gate must pass before any training.

uv run --group x001 python experiments/K2-structure-transfer/audit.py --out results/K2/audit
"""
import argparse
import hashlib
import json
import random
import re
import sys
from collections import Counter, defaultdict
from multiprocessing import Pool
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import symbolic  # noqa: E402
import symbolic_checker as ck  # noqa: E402
from probe_checker import solve  # noqa: E402
from shortcuts import guesses  # noqa: E402

LIMIT = 60.0                                               # %, best shortcut per question type or probe cell
Q = ("WHO", "WHERE", "WHAT")


def setup(sym):
    global BIND, BROKEN, STARTS
    BIND, BROKEN = (np.memmap(Path(sym) / f"train-{s}.bin", dtype=np.uint16, mode="r") for s in ("bind", "broken"))
    STARTS = np.append(np.load(Path(sym) / "train.starts.npy"), len(BIND))


def scan(job):
    """One block of stories: consistency, matching, oracle on BROKEN and shortcuts."""
    lo, hi = job
    c, errors = Counter(), []
    a, b = BIND[STARTS[lo]:STARTS[hi]].tolist(), BROKEN[STARTS[lo]:STARTS[hi]].tolist()
    base = STARTS[lo]
    for k in range(lo, hi):
        x, y = a[STARTS[k] - base:STARTS[k + 1] - base], b[STARTS[k] - base:STARTS[k + 1] - base]
        try:
            p, r = ck.parse(x), ck.parse(y)
            for v, _, said, true in ck.follow(p):
                c["questions", v] += 1
                if said != true:
                    errors.append((k, v))
        except ValueError as e:
            errors.append((k, str(e)))
            continue
        same = [s[:2] for s in p] == [s[:2] for s in r] and sorted(x) == sorted(y)
        kinds = all([ck.kind(t) for t in s[2]] == [ck.kind(t) for t in u[2]] for s, u in zip(p, r))
        distinct = all(len(set(s[2])) == len(s[2]) for s in r)
        c["unmatched"] += not (same and kinds and distinct)
        c["identical"] += x == y
        for v, _, said, true in ck.follow(r, strict=False):
            if true is not None:
                c["oracle broken n", v] += 1
                c["oracle broken", v] += said == true
        if k % 10 == 0:                                    # shortcuts on a tenth of the stories
            for arm, s in (("BIND", p), ("BROKEN", r)):
                for q, (v, _, args) in enumerate(s):
                    if v in Q:
                        c["n", arm, v] += 1
                        for name, g in guesses(s, q).items():
                            c["hit", arm, v, name] += g == args[1]
    return c, errors


def injected(n=3000):
    """Errors the checker must catch: a wrong answer, or an event that contradicts the state."""
    rng = random.Random("k2-inject")
    caught = tried = 0
    for k in rng.sample(range(len(STARTS) - 1), n):
        x = BIND[STARTS[k]:STARTS[k + 1]].tolist()
        p = ck.parse(x)
        pool = {t: sorted({u for _, _, a in p for u in a if ck.kind(u) == t}) for t in "NOP"}
        spots = [(i + 2, "answer") for v, i, _ in p if v in Q]
        spots += [(i + 1, "giver") for v, i, _ in p if v == "GIVE"] + [(i + 3, "from") for v, i, _ in p if v == "TAKE"]
        spots += [(i + 3, "from") for v, i, _ in p if v == "MOVETO"]
        if not spots:                                      # a story with no question and no transfer
            continue
        i, _ = rng.choice(spots)
        others = [u for u in pool[ck.kind(x[i])] if u != x[i]]          # else any entity of the type
        x[i] = rng.choice(others or [u for u in range(4112, 4352) if ck.kind(u) == ck.kind(x[i]) and u != x[i]])
        tried += 1
        try:
            caught += any(said != true for _, _, said, true in ck.follow(ck.parse(x)))
        except ValueError:
            caught += 1
    return caught, tried


def window_hashes(tokens, width=16):
    """Hash of the `width` tokens ending at every position >= width - 1 (64-bit, wrapping)."""
    mult = np.uint64(1099511628211)
    h = np.zeros(len(tokens) - width + 1, dtype=np.uint64)
    for k in range(width):
        h = h * mult + tokens[k:len(tokens) - width + 1 + k].astype(np.uint64) + np.uint64(1)
    return h


def _search(job):
    path, s, size, width, want = job
    tokens = np.memmap(path, dtype=np.uint16, mode="r")
    h = window_hashes(np.asarray(tokens[s:s + size + width - 1]), width)
    return want[np.isin(want, h)].tolist()


def seen_in_training(targets, path, width=16, size=10_000_000):
    """Which of the target hashes occur anywhere in the training tokens."""
    want = np.unique(np.array(targets, dtype=np.uint64))
    n = len(np.memmap(path, dtype=np.uint16, mode="r"))
    with Pool(6) as pool:
        return {h for part in pool.imap_unordered(_search, [(path, s, size, width, want) for s in range(0, n - width, size)])
                for h in part}


def main():
    from tokenizers import Tokenizer
    ap = argparse.ArgumentParser()
    ap.add_argument("--sym", default="data/K2/sym")
    ap.add_argument("--text", default="data/tinystories")
    ap.add_argument("--probes", default="data/K2/probes")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    text, sym, probes, out = Path(a.text), Path(a.sym), Path(a.probes), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    gates = {}

    def gate(name, ok, **numbers):
        gates[name] = {"pass": bool(ok), **numbers}
        print(f"{name:45} {'PASS' if ok else 'FAIL'}  {json.dumps(numbers)[:600]}", flush=True)

    # --- symbolic streams
    setup(sym)
    n, size = len(STARTS) - 1, 5000
    total, errors = Counter(), []
    with Pool(8, setup, (sym,)) as pool:
        for c, e in pool.imap_unordered(scan, [(i, min(n, i + size)) for i in range(0, n, size)]):
            total.update(c)
            errors += e
    caught, tried = injected()
    gate("S1 consistency", not errors and caught == tried > 2500, stories=n, errors=len(errors), injected=tried, caught=caught,
         questions={v: total["questions", v] for v in Q})
    gate("S2 BIND and BROKEN matched", total["unmatched"] == 0, unmatched=total["unmatched"],
         identical_by_chance=total["identical"])
    rule = {arm: {v: {k[3]: round(100 * total[k] / total["n", arm, v], 1) for k in total if k[:3] == ("hit", arm, v)}
                  for v in Q} for arm in ("BIND", "BROKEN")}
    best = {arm: {v: max(r.values()) for v, r in rule[arm].items()} for arm in rule}
    gate("S3 shortcuts on BIND", max(best["BIND"].values()) <= LIMIT, limit=LIMIT, best=best["BIND"], rules=rule["BIND"])
    oracle = {v: round(100 * total["oracle broken", v] / total["oracle broken n", v], 1) for v in Q}
    gate("S4 no binding left in BROKEN", all(oracle[v] <= best["BROKEN"][v] + 1 for v in Q), tracking_the_state=oracle,
         best_shortcut=best["BROKEN"], rules=rule["BROKEN"])
    tv = {s: np.memmap(text / f"{s}.bin", dtype=np.uint16, mode="r") for s in ("train", "valid")}
    gate("S5 disjoint vocabulary", BIND.min() >= 4096 and BROKEN.min() >= 4096 and max(BIND.max(), BROKEN.max()) < 4352
         and max(x.max() for x in tv.values()) < 4096, symbolic=[int(BIND.min()), int(BIND.max())],
         tinystories_max=int(max(x.max() for x in tv.values())))
    m = json.loads((sym / "manifest.json").read_text())
    x, y, ln = symbolic.shard((m["train"]["seed"], 0, 10_000))
    digest = {s: hashlib.sha256((sym / f"train-{s}.bin").read_bytes()).hexdigest() for s in ("bind", "broken")}
    gate("S6 reproducible", np.array_equal(x, BIND[:len(x)]) and np.array_equal(y, BROKEN[:len(y)])
         and digest == m["train"]["sha256"], sha256=digest)

    # --- English pairs
    tok = Tokenizer.from_file(str(text / "tokenizer.json"))
    rows = [json.loads(s) for s in open(probes / "pairs.jsonl")]
    bad_form = bad_answer = 0
    spans, shortcut, count = defaultdict(list), Counter(), Counter()
    for r in rows:
        i1, i2 = (tok.encode(c).ids for c in r["contexts"])
        diff = [k for k, (u, v) in enumerate(zip(i1, i2)) if u != v]
        single = all(len(tok.encode(" " + w).ids) == 1 for w in r["answers"])
        bad_form += not (len(i1) == len(i2) and len(diff) == 2 and sorted(i1) == sorted(i2) and single
                         and r["answers"][0] != r["answers"][1])
        bad_answer += sum(solve(c) != w for c, w in zip(r["contexts"], r["answers"]))
        for ids in (i1, i2):
            span = ids[:diff[-1] + 1][-16:]                 # the state, up to the second traded word
            spans[len(span)].append(window_hashes(np.array(span, dtype=np.uint16), len(span))[0])
        cell = f"{r['family']}-{r['fillers']}"
        for c, w in zip(r["contexts"], r["answers"]):
            said = [t for t in re.findall(r"[A-Za-z]+", c) if t in r["answers"]]
            count[cell] += 1
            shortcut[cell, "last"] += said[-1] == w
            shortcut[cell, "first"] += said[0] == w
            shortcut[cell, "answer_is_first_member"] += w == min(r["answers"])
    wrong = 0
    rng = random.Random("k2-inject-english")
    for r in rng.sample(rows, 2000):                       # the twin's text with this member's answer must fail
        wrong += solve(r["contexts"][0]) != r["answers"][1] and solve(r["contexts"][1]) != r["answers"][0]
    gate("P1 pairs differ in two traded tokens", bad_form == 0, pairs=len(rows), bad=bad_form)
    gate("P2 independent answers", bad_answer == 0 and wrong == 2000, contexts=2 * len(rows), wrong=bad_answer,
         swapped_answers_caught=f"{wrong}/2000")
    rates = {c: {k: round(100 * shortcut[c, k] / count[c], 1) for k in ("last", "first")} for c in count}
    gate("P3 shortcuts on the pairs", max(v for r in rates.values() for v in r.values()) <= LIMIT, limit=LIMIT, rates=rates)
    seen = {}
    for width, hs in sorted(spans.items()):
        found = seen_in_training(hs, text / "train.bin", width)
        seen[width] = sum(int(h) in found for h in hs)
    gate("P4 states not in the training text", sum(seen.values()) <= 0.01 * 2 * len(rows), of=2 * len(rows),
         seen_by_width=seen, contexts_by_width={w: len(h) for w, h in sorted(spans.items())})

    # --- real stories
    items = [json.loads(s) for s in open(probes / "natural.jsonl")]
    stories = [s.strip() for s in (text / "TinyStoriesV2-GPT4-valid.txt").read_text(encoding="utf-8").split("<|endoftext|>")
               if s.strip()]
    heads = [np.array(tok.encode(stories[r["story"]]).ids[:40], dtype=np.uint16) for r in items]
    hh = [int(window_hashes(h, 40)[0]) if len(h) == 40 else None for h in heads]
    inside = seen_in_training([h for h in hh if h is not None], text / "train.bin", 40)
    dup = sum(h in inside for h in hh if h is not None)
    last = np.array([r["last"] == r["answer"] for r in items])
    two = np.array([len(r["candidates"]) == 2 for r in items])
    form = sum(r["answer"] not in r["candidates"] or len(set(r["candidate_ids"])) < 2 or len(r["context"]) >= 512
               or tok.encode(" " + r["answer"]).ids[0] != r["candidate_ids"][r["answer_index"]] for r in items)
    gate("N1 real-story items", form == 0 and dup <= 0.01 * len(items) and min(last.sum(), (~last).sum()) >= 500,
         items=len(items), bad=form, story_also_in_training=dup, right_name_is_last=int(last.sum()),
         two_names=round(100 * two.mean(), 1),
         most_frequent_balanced=round(50 * sum(np.mean([r["most"] == r["answer"] for r, k in zip(items, last) if k == v])
                                               for v in (True, False)), 1))

    # --- batches
    from data import batches, border, phase1, phase2
    starts = np.load(text / "train.starts.npy")
    w2, wt = phase2(text), phase1("TEXT", text, sym)
    line = border(starts)
    story = lambda s: hashlib.blake2b(np.asarray(tv["train"][s:s + 64]).tobytes(), digest_size=8).digest()
    r = np.random.default_rng(0)
    own = {story(s) for s in r.choice(wt.starts, 200_000, replace=False)}
    again = sum(story(s) in own for s in r.choice(w2.starts, 200_000, replace=False))
    b1, b2 = ([x.numpy() for x in batches(phase1(arm, text, sym), 1, 1, 20, 64)] for arm in ("BIND", "BROKEN"))
    non_entity = all(np.array_equal(np.where(u < 4112, u, 0), np.where(v < 4112, v, 0)) for u, v in zip(b1, b2))
    p = [[x.numpy() for x in batches(phase2(text), seed, 2, 20, 64)] for seed in (1, 1, 2)]
    gate("B1 phases and arms", w2.starts.max() + 513 <= line <= wt.starts.min() and non_entity
         and all(np.array_equal(u, v) for u, v in zip(p[0], p[1])) and not np.array_equal(p[0][0], p[2][0]),
         phase2_stories=len(w2.starts), text_stories=len(wt.starts), same_opening_in_both_samples=again,
         symbolic_windows=len(phase1("BIND", text, sym).starts))

    ok = all(g["pass"] for g in gates.values())
    (out / "audit.json").write_text(json.dumps({"pass": ok, "gates": gates}, indent=1))
    print("AUDIT", "PASS" if ok else "FAIL")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
