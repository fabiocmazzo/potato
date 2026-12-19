"""G9 story novelty by streaming, for sets too large for audit.py, plus the binding pairs.

Same criterion as audit.py: determined and control probes <= 1% seen as a training prefix, underdetermined 0.
uv run python experiments/K1-acquisition-order/novelty.py --data data/K1/pilot-6m --out results/K1/pilot-6m-checks
"""
import argparse
import collections
import json
import sys
from pathlib import Path

from binding import build
import checker as ch
from generate import CONTROLS, DETERMINED

OUTCOMES = {w for pair in ch.PAIRS.values() for w in pair}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--rate", choices=("r01", "r05"), default="r05")
    a = ap.parse_args()
    where, total = collections.defaultdict(set), collections.Counter()
    items = [(r["type"], r["context"]) for r in map(json.loads, open(Path(a.data) / "probes.jsonl"))]
    items += [(r["type"], c) for r in build(3) for c in r["contexts"]]
    for i, (t, c) in enumerate(items):
        where[" ".join(ch.split_stories(c.split())[-1])].add((t, i))
        total[t] += 1
    seen = set()
    for s in ("D", "C"):
        with open(Path(a.data) / f"{s}-main-{a.rate}.txt") as f:
            for line in f:
                toks = line.split()
                for j, w in enumerate(toks):
                    if w in OUTCOMES:
                        seen |= where.get(" ".join(toks[:j]), set())
    n = collections.Counter(t for t, _ in seen)
    res = {t: n[t] / total[t] for t in total}
    ok = all(v <= (0.01 if t in DETERMINED + CONTROLS or t.startswith("B") else 0) for t, v in res.items())
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "novelty.json").write_text(json.dumps({"seen_as_training_prefix": res, "pass": ok,
                                                    "seen_items": sorted(i for _, i in seen)}, indent=1))
    print("novelty", "PASS" if ok else "FAIL", res)
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
