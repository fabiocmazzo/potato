"""Audit of what predicts success in the raw generator runs (generator-v2.md, items 2, 4 and 5).

For each attempt, records whether it succeeded, split by action and by attributes of the moved item.
Gate 5 of V2 reads `too_deep` from here.

Run: uv run python -m potato.audit v1|v2 OUT.json
"""
import json
import sys
from collections import Counter
from multiprocessing import Pool
from pathlib import Path
from random import Random

from .calibrate import VERSIONS
from .generate import run, too_deep
from .world import NONE, Kind, World

RUNS = {"S0": 100_000, "W0": 0}               # W0 has no failures; other regimes use DEFAULT_RUNS
DEFAULT_RUNS = 10_000
SKIP = (Kind.MOVE, Kind.OBSERVE)


def item_of(kind, args):
    return args[2] if kind == Kind.GIVE else args[1]


def describe_attempt(w, kind, args):
    """Attributes of an attempt that should not, by themselves, decide whether it succeeds."""
    x = item_of(kind, args)
    after = w.copy()
    after.force(kind, args)
    try:
        result = after.depth(x)
    except ValueError:
        result = "cycle"
    contents = sum(1 for i in range(len(w.parent)) if i != x and w.parent[i] != NONE and w.inside(i, x))
    target = w.depth(args[2]) if kind in (Kind.INSERT, Kind.REMOVE) else None
    return {"result_depth": result, "contents": min(contents, 3), "target_depth": target}


def chunk(job):
    name, start, end = job
    regime = next(r for v in VERSIONS.values() for r in v if r.name == name)
    counts = {k: Counter() for k in ("result_depth", "contents", "target_depth", "moved_before")}
    deep = Counter()
    for i in range(start, end):
        rng = Random(f"audit/{name}/{i}")
        length = rng.randint(*regime.lengths)
        types, _, states, actions, success = run(rng, regime, length)
        moved = set()
        for parent, (kind, args), ok in zip(states, actions, success):
            if kind in SKIP:
                continue
            w = World(types, parent)
            if too_deep(w, kind, args, regime.max_depth):
                deep[kind.name, ok] += 1
            a = describe_attempt(w, kind, args)
            a["moved_before"] = item_of(kind, args) in moved
            for k in counts:
                counts[k][kind.name, a[k], ok] += 1
            if ok:
                moved.add(item_of(kind, args))
    return counts, deep


def table(counter):
    """kind -> value -> [successes, attempts, success rate]."""
    out = {}
    for (kind, value, ok), n in counter.items():
        cell = out.setdefault(kind, {}).setdefault(str(value), [0, 0])
        cell[0] += n * ok
        cell[1] += n
    for cells in out.values():
        for c in cells.values():
            c.append(round(c[0] / c[1], 4))
    return {k: dict(sorted(v.items())) for k, v in sorted(out.items())}


def audit(version, pool):
    result = {}
    for regime in VERSIONS[version]:
        n = RUNS.get(regime.name.removesuffix("-v2"), DEFAULT_RUNS)
        if not n:
            continue
        step = 1000 if regime.lengths[1] < 100 else 100
        parts = pool.map(chunk, [(regime.name, s, min(s + step, n)) for s in range(0, n, step)])
        counts = {k: sum((p[0][k] for p in parts), Counter()) for k in parts[0][0]}
        deep = sum((p[1] for p in parts), Counter())
        result[regime.name] = {"runs": n, "limit": regime.max_depth,
                               "too_deep": {"succeeded": sum(v for (_, ok), v in deep.items() if ok),
                                            "failed": sum(v for (_, ok), v in deep.items() if not ok),
                                            "by_action": {f"{k}/{'ok' if ok else 'fail'}": v
                                                          for (k, ok), v in sorted(deep.items())}},
                               **{k: table(c) for k, c in counts.items()}}
        print(regime.name, json.dumps(result[regime.name]["too_deep"]), flush=True)
    return result


def always(tables):
    """Cells with at least 100 attempts that always or never succeed."""
    out = []
    for name, r in tables.items():
        for attr in ("result_depth", "contents", "target_depth", "moved_before"):
            for kind, cells in r[attr].items():
                for value, (ok, n, _) in cells.items():
                    if n >= 100 and ok in (0, n):
                        out.append({"regime": name, "attribute": attr, "action": kind, "value": value,
                                    "attempts": n, "succeeded": ok})
    return out


def main(version, out):
    with Pool() as pool:
        result = audit(version, pool)
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    Path(out).write_text(json.dumps({"version": version, "regimes": result, "always_or_never": always(result)},
                                    indent=1) + "\n")


if __name__ == "__main__":
    main(*sys.argv[1:])
