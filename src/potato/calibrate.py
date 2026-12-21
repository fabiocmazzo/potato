"""Choose main queries so that shortcuts carry no information about the answer.

Raw trajectories are full of shortcuts: most entities are never manipulated. For each
(regime, depth, length) cell this fits one log-weight per shortcut (raking) so that each
shortcut is right as often as a random guess and no partial tracker is right more than
half of the time, and episodes are then accepted with
probability proportional to their weight. The weights are stored in calibration.json.

Regenerate with: uv run python -m potato.calibrate          (generator V1, calibration.json)
                 uv run python -m potato.calibrate v2       (generator V2, calibration-v2.json)
"""
import json
import sys
from functools import cache
from math import exp, log
from multiprocessing import Pool
from pathlib import Path
from random import Random

from .generate import V1, V2, cut
from .heuristics import PARTIAL_TRACKERS, SHORTCUTS

PATH = Path(__file__).with_name("calibration.json")
PATHS = {"v1": PATH, "v2": Path(__file__).with_name("calibration-v2.json")}
VERSIONS = {"v1": V1, "v2": V2}
REGIMES = {r.name: r for r in V1 + V2}
CHANCE = 0.25
PARTIAL_LIMIT = 0.5               # an upper bound: partial trackers are never pushed up to it
RULES = {**SHORTCUTS, **PARTIAL_TRACKERS}
UNAIDED = 400                     # sample until this many cases are missed by every rule


def targets(regime):
    """In W0 nothing fails, so the partial trackers are often the correct solution."""
    partial = PARTIAL_TRACKERS if regime.attempts else ()
    return {**dict.fromkeys(SHORTCUTS, CHANCE), **dict.fromkeys(partial, PARTIAL_LIMIT)}


def hits(regime, types, init, actions, x, answer):
    return tuple(int(RULES[n](types, init, actions, x) == answer) for n in targets(regime))


def fit(job):
    name, depth, length = job
    regime = REGIMES[name]
    goal = list(targets(regime).values())
    counts, total, index, zero = {}, 0, 0, (0,) * len(goal)
    while counts.get(zero, 0) < UNAIDED or total < 10000:
        rng = Random(f"calibration/{name}/{depth}/{length}/{index}")
        index += 1
        for types, _, init, actions, _, w, x in cut(rng, regime, depth, length):
            h = hits(regime, types, init, actions, x, w.location(x))
            counts[h] = counts.get(h, 0) + 1
            total += 1
    theta = [0.0] * len(goal)
    for _ in range(400):
        worst = 0.0
        for k, g in enumerate(goal):
            mass = {h: c * exp(sum(t for t, b in zip(theta, h) if b)) for h, c in counts.items()}
            p = sum(m for h, m in mass.items() if h[k]) / sum(mass.values())
            p = min(max(p, 1e-6), 1 - 1e-6)
            bound = 0.0 if g == PARTIAL_LIMIT else 8.0
            new = min(max(theta[k] + log(g / (1 - g)) - log(p / (1 - p)), -8.0), bound)
            worst = max(worst, abs(new - theta[k]))
            theta[k] = new
        if worst < 1e-3:
            break
    logs = {h: sum(t for t, b in zip(theta, h) if b) for h in counts}
    top = max(logs.values())
    rate = sum(c * exp(logs[h] - top) for h, c in counts.items()) / total
    return f"{name}/{depth}/{length}", {"theta": [round(t, 4) for t in theta], "top": round(top, 4),
                                       "acceptance": round(rate, 4), "error": round(worst, 4), "cases": total}


@cache
def table():
    return {k: v for p in PATHS.values() if p.exists() for k, v in json.loads(p.read_text()).items()}


def accept(rng, regime, depth, length, types, init, actions, x, answer):
    cell = table()[f"{regime.name}/{depth}/{length}"]
    need = cell["top"] + log(rng.random() or 5e-324)            # accept if the total weight exceeds this
    weights = list(zip(cell["theta"], targets(regime)))
    total, hope = 0.0, sum(max(t, 0.0) for t, _ in weights)
    for t, name in weights:
        hope -= max(t, 0.0)
        if RULES[name](types, init, actions, x) == answer:
            total += t
            if total + hope <= need:
                return False                                    # no later rule can make up for it
    return total > need


def main(version="v1"):
    jobs = [(r.name, d, n) for r in VERSIONS[version] for d in r.depths
            for n in range(r.lengths[0], r.lengths[1] + 1)]
    with Pool() as pool:
        out = {}
        for name, cell in pool.imap_unordered(fit, jobs):
            out[name] = cell
            print(name, cell["acceptance"], flush=True)
    PATHS[version].write_text(json.dumps(dict(sorted(out.items())), indent=0) + "\n")
    print("cells", len(out), "lowest acceptance", min(c["acceptance"] for c in out.values()),
          "largest error", max(c["error"] for c in out.values()))


if __name__ == "__main__":
    main(*sys.argv[1:])
