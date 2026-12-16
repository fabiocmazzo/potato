"""Exploratory audit of the generator and its calibration, V1 against V2. See v2-audit.md.

CPU only. Does not change the generator or any data.

uv run python experiments/D000/exploratory/v2_audit.py OUTDIR [RUNS_PER_CELL]
"""
import json
import sys
from collections import Counter, defaultdict
from math import exp
from multiprocessing import Pool
from pathlib import Path
from random import Random

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from limit_oracle import load                                            # noqa: E402

from potato.calibrate import REGIMES, RULES, hits, table, targets        # noqa: E402
from potato.generate import candidates, cut, initial_state, run, too_deep  # noqa: E402
from potato.heuristics import PARTIAL_TRACKERS, initial_world            # noqa: E402
from potato.world import ACTIONS, NONE, Kind, Type, World                # noqa: E402

VERSIONS = {"v1": "S0", "v2": "S0-v2"}
DATA = {"v1": "data/train.npz", "v2": "data/v2/train.npz"}
CELLS = [(d, n) for d in (1, 2, 3) for n in range(8, 17)]
MOVING = (Kind.TAKE, Kind.GIVE, Kind.DROP, Kind.INSERT, Kind.REMOVE)


# ---------- structure ----------

def item_of(kind, args):
    return args[2] if kind == Kind.GIVE else args[1]


def height(w, x):
    """Levels below x: 0 if empty, 1 if it holds something, 2 if that holds something too."""
    base, low = w.depth(x), 0
    for i in range(len(w.parent)):
        if i != x and w.parent[i] != NONE and w.inside(i, x):
            low = max(low, w.depth(i) - base)
    return low


def state_metrics(w):
    t, items = w.types, [i for i, u in enumerate(w.types) if u in (Type.OBJECT, Type.CONTAINER)]
    h = {i: height(w, i) for i in items}
    d = {i: w.depth(i) for i in items}
    return {"item_at_depth_3": float(any(v >= 3 for v in d.values())),
            "items_at_depth_3": sum(v >= 3 for v in d.values()),
            "box_in_box": sum(t[i] == Type.CONTAINER and t[w.parent[i]] == Type.CONTAINER for i in items),
            "subtree_of_height_2": float(any(v >= 2 for v in h.values())),
            "agent_carries_subtree": float(any(t[w.parent[i]] == Type.AGENT and h[i] >= 1 for i in items)),
            "agent_carries_height_2": float(any(t[w.parent[i]] == Type.AGENT and h[i] >= 2 for i in items))}


def attempt_metrics(w, actions):
    """Counts over the attempts that move an item, replayed from w (w is changed)."""
    c = Counter()
    for kind, args in actions:
        if kind not in MOVING:
            w.apply(kind, args)
            continue
        x = item_of(kind, args)
        h, ok = height(w, x), all(w.conditions(kind, args))
        held = w.types[w.parent[x]] == Type.AGENT
        tag = "ok" if ok else "fail"
        c["attempts"] += 1
        c[tag] += 1
        if h >= 1:
            c[f"{tag}_height_1+"] += 1
            c[f"{tag}_{kind.name}_height_1+"] += 1
            if held:
                c[f"{tag}_carried_subtree"] += 1
        if h >= 2:
            c[f"{tag}_height_2"] += 1
        w.apply(kind, args)
    return c


METRICS = ("item_at_depth_3", "items_at_depth_3", "box_in_box", "subtree_of_height_2", "agent_carries_subtree",
           "agent_carries_height_2", "attempts", "fail", "fail_height_1+", "fail_height_2", "fail_carried_subtree",
           "ok_height_1+", "ok_height_2", "ok_carried_subtree",
           *(f"fail_{k.name}_height_1+" for k in MOVING), *(f"ok_{k.name}_height_1+" for k in MOVING))


def case_metrics(types, init, actions):
    w = initial_world(types, init)
    m = state_metrics(w)
    m.update(attempt_metrics(w, actions))
    return [float(m.get(k, 0)) for k in METRICS]


# ---------- stages 1 and 2: initial_state() and run() ----------

def early_stages(job):
    version, start, end = job
    regime = REGIMES[VERSIONS[version]]
    init, along, attempts = np.zeros(len(METRICS)), np.zeros(len(METRICS)), np.zeros(len(METRICS))
    states_seen = 0
    for i in range(start, end):
        length = Random(f"v2-audit-length/{i}").randint(*regime.lengths)
        w, _ = initial_state(Random(f"v2-audit/{i}"), regime)
        init += case_metrics(w.types, [(Kind.INIT_AT, (c, p)) for c, p in enumerate(w.parent) if p != NONE], [])
        types, _, states, actions, _ = run(Random(f"v2-audit/{i}"), regime, length)   # same initial state
        for p in states:
            m = state_metrics(World(types, p))
            along[:6] += [m[k] for k in METRICS[:6]]
        states_seen += len(states)
        a = attempt_metrics(World(types, states[0]), actions)
        attempts += [a.get(k, 0) for k in METRICS]
    return init, along, states_seen, attempts, end - start


# ---------- stages 3 and 4: cut() and episode(), with the calibration weights ----------

def cell_job(job):
    version, depth, length, runs = job
    regime = REGIMES[VERSIONS[version]]
    cell = table()[f"{regime.name}/{depth}/{length}"]
    theta, top = cell["theta"], cell["top"]
    k = len(theta)
    sums = {s: np.zeros(k + len(METRICS)) for s in ("all", "predicted", "effective")}
    mass = {s: 0.0 for s in sums}
    patterns = defaultdict(lambda: [0.0, 0.0, 0.0])          # all, predicted, effective
    over = Counter()
    accepted = np.zeros(3)                                   # P(0), P(1), P(2 or more) per run, summed
    for r in range(runs):
        rng = Random(f"v2-audit-cut/{version}/{depth}/{length}/{r}")
        none_yet, dist = 1.0, [1.0, 0.0, 0.0]
        for types, _, init, actions, _, w, x in cut(rng, regime, depth, length):
            h = hits(regime, types, init, actions, x, w.location(x))
            logw = sum(t for t, b in zip(theta, h) if b)
            p = min(1.0, exp(logw - top))
            sel = p * none_yet
            none_yet *= 1 - p
            dist = [dist[0] * (1 - p), dist[1] * (1 - p) + dist[0] * p, dist[2] + dist[1] * p]
            row = np.array([*h, *case_metrics(types, init, actions)])
            for s, wt in (("all", 1.0), ("predicted", p), ("effective", sel)):
                sums[s] += wt * row
                mass[s] += wt
            pat = patterns[h]
            pat[0] += 1
            pat[1] += p
            pat[2] += sel
            over["cases"] += 1
            if logw > top + 1e-9:
                over["above_top"] += 1
                over["above_top_predicted_mass"] += p
                over["above_top_effective_mass"] += sel
        accepted += dist
    return version, depth, length, {s: (sums[s] / mass[s]).tolist() if mass[s] else None for s in sums}, \
        {s: mass[s] for s in mass}, {str(h): v for h, v in patterns.items()}, dict(over), (accepted / runs).tolist(), k


# ---------- stage 4 in the data as built ----------

def data_job(job):
    version, index = job
    regime = REGIMES[VERSIONS[version]]
    out = defaultdict(lambda: [0, None, Counter()])
    for types, init, actions, query in load(DATA[version], index):
        x, answer, depth = int(query[0][1]), int(query[0][2]), int(query[0][3])
        key = (depth, len(actions))
        cell = table()[f"{regime.name}/{depth}/{len(actions)}"]
        h = hits(regime, types, init, actions, x, answer)
        row = np.array([*h, *case_metrics(types, init, actions)])
        o = out[key]
        o[0] += 1
        o[1] = row if o[1] is None else o[1] + row
        o[2]["above_top"] += sum(t for t, b in zip(cell["theta"], h) if b) > cell["top"] + 1e-9
    return {k: (v[0], v[1].tolist(), dict(v[2])) for k, v in out.items()}


# ---------- point 2: what the V2 filter removes ----------

def broken_name(kind, args, w):
    broken = [n for n, ok in enumerate(w.conditions(kind, args)) if not ok]
    return broken


def filter_job(job):
    version, start, end = job
    regime = REGIMES[VERSIONS[version]]
    candidates_seen, realized = Counter(), Counter()
    for i in range(start, end):
        length = Random(f"v2-audit-length/{i}").randint(*regime.lengths)
        types, by, states, actions, success = run(Random(f"v2-audit/{i}"), regime, length)
        pool = {k: candidates(k, by) for k in MOVING}
        for p, (kind, args) in zip(states, actions):
            w = World(types, p)
            if i < start + (end - start) // 4:                  # candidates on a quarter of the runs: slow
                for k in MOVING:
                    for a in pool[k]:
                        broken = broken_name(k, a, w)
                        if len(broken) > 1:
                            continue
                        x = item_of(k, a)
                        key = (k.name, "valid" if not broken else f"broken_{broken[0]}", min(height(w, x), 3),
                               w.depth(x))
                        deep = too_deep(w, k, a, regime.max_depth)
                        candidates_seen[(*key, "eligible")] += 1
                        candidates_seen[(*key, "removed_by_v2_rule")] += deep
                        candidates_seen[(*key, "removed_by_v1_rule")] += deep and not broken
            if kind in MOVING:
                broken = broken_name(kind, args, w)
                x = item_of(kind, args)
                realized[(kind.name, "valid" if not broken else f"broken_{broken[0]}", min(height(w, x), 3),
                          w.depth(x))] += 1
    return candidates_seen, realized


def main(out, runs="1200"):
    runs, out = int(runs), Path(out)
    out.mkdir(parents=True, exist_ok=True)
    result = {"metrics": list(METRICS), "rules": {}, "notes": "exploratory; see v2-audit.md"}
    with Pool() as pool:
        # stages 1 and 2
        early = {}
        for v in VERSIONS:
            parts = pool.map(early_stages, [(v, s, s + 250) for s in range(0, 20_000, 250)])
            init = sum(p[0] for p in parts); along = sum(p[1] for p in parts)
            states = sum(p[2] for p in parts); attempts = sum(p[3] for p in parts); n = sum(p[4] for p in parts)
            early[v] = {"runs": n,
                        "initial_state": dict(zip(METRICS[:6], (init[:6] / n).round(4).tolist())),
                        "run_states": dict(zip(METRICS[:6], (along[:6] / states).round(4).tolist())),
                        "run_attempts_per_run": dict(zip(METRICS[6:], (attempts[6:] / n).round(3).tolist()))}
            print("early", v, flush=True)
        result["stages_1_2"] = early
        # point 2
        filt = {}
        for v in VERSIONS:
            parts = pool.map(filter_job, [(v, s, s + 100) for s in range(0, 4000, 100)])
            cand = sum((p[0] for p in parts), Counter()); real = sum((p[1] for p in parts), Counter())
            filt[v] = {"candidates": {"/".join(map(str, k)): n for k, n in sorted(cand.items())},
                       "realized": {"/".join(map(str, k)): n for k, n in sorted(real.items())}}
            print("filter", v, flush=True)
        result["point_2"] = filt
        # stages 3 and 4 (sampled), points 1 and 4
        cells = {}
        for v, d, n, means, mass, patterns, over, accepted, k in pool.imap_unordered(
                cell_job, [(v, d, n, runs) for v in VERSIONS for d, n in CELLS]):
            names = list(targets(REGIMES[VERSIONS[v]]))
            result["rules"][v] = names
            cells.setdefault(v, {})[f"{d}/{n}"] = {"means": means, "mass": mass, "over": over,
                                                   "accepted_per_run": accepted, "patterns": patterns}
            print("cell", v, d, n, flush=True)
        result["cells"] = cells
        # stage 4 in the built data
        rng = np.random.default_rng(7)
        built = {}
        for v in VERSIONS:
            index = np.sort(rng.choice(2_000_000, 40_000, replace=False))
            parts = pool.map(data_job, [(v, index[s:s + 1000]) for s in range(0, len(index), 1000)])
            merged = {}
            for p in parts:
                for key, (c, row, o) in p.items():
                    m = merged.setdefault(f"{key[0]}/{key[1]}", [0, np.zeros(len(row)), Counter()])
                    m[0] += c; m[1] += row; m[2].update(o)
            built[v] = {k: {"n": c, "means": (row / c).tolist(), "above_top": o.get("above_top", 0)}
                        for k, (c, row, o) in merged.items()}
            print("data", v, flush=True)
        result["built_data"] = built
    (out / "v2-audit.json").write_text(json.dumps(result) + "\n")


if __name__ == "__main__":
    main(*sys.argv[1:])
