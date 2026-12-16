"""Dataset gates from section 4 of the D000 protocol. Writes JSON and fails if a gate fails.

Run: uv run python -m potato.gates results/D000/gates.json             (generator V1)
     uv run python -m potato.gates results/D000/gates-v2.json v2       (generator V2, adds gates 5 and 6)
"""
import json
import subprocess
import sys
from collections import Counter
from math import log, sqrt
from multiprocessing import Pool
from pathlib import Path
from random import Random

from .audit import audit
from .calibrate import CHANCE, PARTIAL_LIMIT, PATHS, REGIMES, RULES, VERSIONS
from .generate import candidates, episode, initial_state, too_deep
from .heuristics import PARTIAL_TRACKERS, SHORTCUTS, initial_world, three_hops
from .reference import FactWorld
from .world import ACTIONS, INIT_KIND, NONE, Kind, Type, World

MARGIN = 0.10
ORACLE_RUNS = 100_000
EPISODES = {"S1-300": 4000}
DEFAULT_EPISODES = 8000


def oracle_chunk(chunk):
    """Uniform random attempts, most of them invalid, checked against the second implementation."""
    regime, wrong, outcomes = REGIMES["S5-6"], 0, Counter()
    for i in chunk:
        rng = Random(f"oracle/{i}")
        w, by = initial_state(rng, regime)
        ref = FactWorld(w.types, [(INIT_KIND[w.types[p]], (c, p)) for c, p in enumerate(w.parent) if p != NONE])
        pool = {k: candidates(k, by) for k in ACTIONS}
        for _ in range(20):
            kind = rng.choice(ACTIONS)
            options = pool[kind]
            if rng.random() < 0.5:
                options = [o for o in options if all(w.conditions(kind, o))] or options
            args = rng.choice(options)
            ok = w.apply(kind, args)
            outcomes[kind.name, ok] += 1
            wrong += ok != ref.step(kind, args)
            w.check()
        for x in range(len(w.types)):
            if w.types[x] in (Type.OBJECT, Type.CONTAINER):
                wrong += any(w.answer(q, x) != ref.answer(q, x)
                             for q in (Kind.Q_LOCATION, Kind.Q_CONTAINER, Kind.Q_HOLDER))
    return wrong, outcomes


def describe(job):
    """Everything the gates need from one episode."""
    name, i = job
    rng = Random(f"gates-aux/{name}/{i}")
    ep = episode("gates", 0, i, REGIMES[name])
    x, ans = ep.queries[0][1], ep.answers[0]
    guess = {n: f(ep.types, ep.init, ep.actions, x) for n, f in RULES.items()}
    chain = three_hops(ep.types, ep.init, ep.actions, x)
    locations = [e for e, t in enumerate(ep.types) if t == Type.LOCATION]
    support = {l: tuple(int(g == l) for g in guess.values()) for l in locations}

    # the simulator must commute with renaming the entities
    perm = list(range(len(ep.types)))
    rng.shuffle(perm)
    types, parent = [None] * len(perm), [NONE] * len(perm)
    for e, t in enumerate(ep.types):
        types[perm[e]] = t
    for _, (c, p) in ep.init:
        parent[perm[c]] = perm[p]
    w = World(types, parent)
    ok = [w.apply(k, tuple(perm[a] for a in args)) for k, args in ep.actions]

    # attempts whose effect would go beyond the depth limit, valid or not (gate 6)
    v, deep = initial_world(ep.types, ep.init), 0
    for k, args in ep.actions:
        deep += too_deep(v, k, args, REGIMES[name].max_depth)
        v.apply(k, args)
    same = ok == ep.success and w.location(perm[x]) == perm[ans]

    return {"hit": {n: int(g == ans) for n, g in guess.items()},
            "three_hops": CHANCE if chain is None else float(chain == ans),
            "support": list(support.values()), "truth": locations.index(ans), "slot": ans,
            "permutes": same, "too_deep": deep, "depth": ep.depths[0], "length": len(ep.actions),
            "touched": any(x in a for _, a in ep.actions),
            "events": [(k.name, tuple(int(ep.types[a]) for a in args), s)
                       for (k, args), s in zip(ep.actions, ep.success)],
            "shallow_same": None if len(ep.queries) < 4 else int(guess_shallow(ep))}


def guess_shallow(ep):
    return SHORTCUTS["assume_failure"](ep.types, ep.init, ep.actions, ep.queries[3][1]) == ep.answers[3]


def combined(rows, names):
    """Best use of several rules together: score each location by the set of rules naming it."""
    keep = [n for n, rule in enumerate(RULES) if rule in names]
    half = len(rows) // 2
    yes, no = Counter(), Counter()
    for r in rows[:half]:
        for j, s in enumerate(r["support"]):
            s = tuple(s[n] for n in keep)
            (yes if j == r["truth"] else no)[s] += 1
    def score(s):
        s = tuple(s[n] for n in keep)
        return log((yes[s] + 1) / (no[s] + 3))

    return sum(max(range(4), key=lambda j: (score(r["support"][j]), j)) == r["truth"]
               for r in rows[half:]) / (len(rows) - half)


def success_from_event(rows):
    """Balanced accuracy of predicting success from the event alone (kind and argument types)."""
    half, table = len(rows) // 2, {}
    skip = ("MOVE", "OBSERVE")
    for r in rows[:half]:
        for k, t, s in r["events"]:
            table.setdefault((k, t), [1, 1])[s] += 1
    right, count = [0, 0], [0, 0]
    for r in rows[half:]:
        for k, t, s in r["events"]:
            if k not in skip:
                f, g = table.get((k, t), (1, 1))
                right[s] += (g > f) == s
                count[s] += 1
    return sum(a / b for a, b in zip(right, count) if b) / sum(b > 0 for b in count)


def correlation(a, b):
    ma, mb = sum(a) / len(a), sum(b) / len(b)
    sa, sb = sqrt(sum((x - ma) ** 2 for x in a)), sqrt(sum((x - mb) ** 2 for x in b))
    return sum((x - ma) * (y - mb) for x, y in zip(a, b)) / (sa * sb) if sa and sb else 0.0


def mean(v):
    v = list(v)
    return round(sum(v) / len(v), 4) if v else None


def report(name, rows):
    rates = Counter((k, s) for r in rows for k, _, s in r["events"])
    kinds = sorted({k for k, _ in rates})
    by_depth = {d: [r for r in rows if r["depth"] == d] for d in REGIMES[name].depths}
    slots = Counter(r["slot"] for r in rows)
    return {"episodes": len(rows),
            "rules": {n: mean(r["hit"][n] for r in rows) for n in RULES},
            "rules_by_depth": {d: {n: mean(r["hit"][n] for r in g) for n in RULES} for d, g in by_depth.items()},
            "three_hops": mean(r["three_hops"] for r in rows),
            "combined_shortcuts": round(combined(rows, SHORTCUTS), 4),
            "combined_rules": round(combined(rows, RULES), 4),
            "success_from_event": round(success_from_event(rows), 4),
            "success_rate": {k: round(rates[k, True] / (rates[k, True] + rates[k, False]), 3) for k in kinds},
            "most_common_answer_slot": round(max(slots.values()) / len(rows), 4),
            "depth_length_correlation": round(correlation([r["depth"] for r in rows], [r["length"] for r in rows]), 4),
            "queried_item_mentioned": mean(r["touched"] for r in rows),
            "shallow_query_assume_failure": mean(r["shallow_same"] for r in rows if r["shallow_same"] is not None),
            "permutation_errors": sum(not r["permutes"] for r in rows),
            "too_deep_attempts": sum(r["too_deep"] for r in rows)}


def main(out, version="v1"):
    names = [r.name for r in VERSIONS[version]]
    with Pool() as pool:
        chunks = [range(i, i + 1000) for i in range(0, ORACLE_RUNS, 1000)]
        parts = pool.map(oracle_chunk, chunks)
        regimes = {}
        raw = audit(version, pool) if version == "v2" else None
        for name in names:
            n = EPISODES.get(name, DEFAULT_EPISODES)
            regimes[name] = report(name, pool.map(describe, [(name, i) for i in range(n)], chunksize=50))
            print(name, json.dumps(regimes[name]["rules"]), "combined shortcuts",
                  regimes[name]["combined_shortcuts"], "all", regimes[name]["combined_rules"], flush=True)
    outcomes = sum((p[1] for p in parts), Counter())
    mismatches = sum(p[0] for p in parts)
    limit = round(CHANCE + MARGIN, 4)
    worst = {n: max((r["rules"][k], k) for k in SHORTCUTS) for n, r in regimes.items()}
    partial = {n: max((r["rules"][k], k) for k in PARTIAL_TRACKERS) for n, r in regimes.items() if REGIMES[n].attempts}
    gates = {
        "1_simulator_agrees": mismatches == 0,
        "2_no_shortcut_above_35": all(v <= limit for v, _ in worst.values()),
        "3_partial_trackers_below_70": all(v < 0.70 for v, _ in partial.values()),
        "4_permutation": all(r["permutation_errors"] == 0 for r in regimes.values()),
    }
    if raw is not None:
        gates["5_no_attempt_beyond_the_limit"] = all(not sum(r["too_deep"][k] for k in ("succeeded", "failed"))
                                                     for r in raw.values())
        gates["6_limit_not_exercised_in_episodes"] = all(r["too_deep_attempts"] == 0 for r in regimes.values())
    rev = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    dirty = bool(subprocess.run(["git", "status", "--porcelain"], capture_output=True, text=True).stdout)
    result = {"version": version, "gates": gates, "git_revision": rev, "git_dirty": dirty, "limits": {"shortcut": limit, "partial": 0.70,
              "partial_calibration": PARTIAL_LIMIT},
              "oracle": {"runs": ORACLE_RUNS, "mismatches": mismatches,
                         "outcomes": {f"{k}/{'ok' if s else 'fail'}": n for (k, s), n in sorted(outcomes.items())}},
              "worst_shortcut": worst, "worst_partial": partial,
              "calibration_cells": len(json.loads(PATHS[version].read_text())), "regimes": regimes}
    if raw is not None:
        result["raw_runs_too_deep"] = {n: r["too_deep"] for n, r in raw.items()}
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    Path(out).write_text(json.dumps(result, indent=1) + "\n")
    print(json.dumps(gates, indent=1))
    return 0 if all(gates.values()) else 1


if __name__ == "__main__":
    sys.exit(main(*sys.argv[1:]))
