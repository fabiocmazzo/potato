"""K1 pilot analysis (protocol section 9): competence, rule plateau, room on XI, variance components, power and
reference values for the section 5.3 labels. Reads only M, N and F pilot runs.

uv run python experiments/K1-acquisition-order/pilot_analysis.py --runs runs/K1-pilot/pilot-g3 --out results/K1/pilot
"""
import argparse
import json
import re
from collections import defaultdict
from pathlib import Path

import numpy as np

DETERMINED = ["R", "O", "NF", "X", "XK-seen"]
GATE = 0.95
PRIMARY = "C020"
END_D = "D100"
MIN_EFFECT = 5.0      # pp, section 6.3
EQUIV = 2.0           # pp, section 6.2
N_SEEDS = 10
NAME = re.compile(r"(?P<world>main|N|F)-(?P<rate>r01|r05)-M-i(?P<init>\d+)-o(?P<order>\d+)-lr(?P<lr>[\d.e-]+)$")
RNG = np.random.default_rng(0)


def load(root):
    runs = []
    for d in sorted(Path(root).iterdir()):
        m = NAME.match(d.name)
        if not m or not (d / "done.json").exists():
            continue
        evals = {e["mark"]: e for e in map(json.loads, (d / "evals.jsonl").read_text().splitlines())}
        runs.append({**m.groupdict(), "init": int(m["init"]), "order": int(m["order"]), "name": d.name,
                     "evals": evals})
    return runs


def acc(run, mark, probe):
    return run["evals"][mark]["probes"][probe].get("accuracy")


def eff(run, mark, probe):
    return run["evals"][mark]["probes"][probe]["effect_pp"]


def competence(runs):
    out = {}
    for r in runs:
        row = {}
        for mark in (END_D, PRIMARY):
            a = {p: acc(r, mark, p) for p in DETERMINED}
            row[mark] = {"accuracy": a, "pass": all(v >= GATE for v in a.values())}
        out[r["name"]] = row
    return out


def plateau(runs):
    """First D checkpoint from which R and O stay at or above the gate through the end of D."""
    out = {}
    for r in runs:
        marks = sorted(m for m in r["evals"] if m.startswith("D"))
        first = None
        for i, m in enumerate(marks):
            if all(acc(r, x, p) >= GATE for x in marks[i:] for p in ("R", "O")):
                first = m
                break
        out[r["name"]] = {"first_stable": first, "before_50pct": first is not None and int(first[1:]) < 50}
    return out


def two_way(y):
    """Two-way random effects without replication. y[init, order]. Returns variance components (floored at 0)."""
    a, b = y.shape
    g = y.mean()
    ms_i = b * ((y.mean(1) - g) ** 2).sum() / (a - 1)
    ms_o = a * ((y.mean(0) - g) ** 2).sum() / (b - 1)
    res = y - y.mean(1, keepdims=True) - y.mean(0, keepdims=True) + g
    ms_r = (res ** 2).sum() / ((a - 1) * (b - 1))
    return {"init": max((ms_i - ms_r) / b, 0.0), "order": max((ms_o - ms_r) / a, 0.0), "residual": ms_r,
            "ms": {"init": ms_i, "order": ms_o, "residual": ms_r}}


def t_crit(df, q, n=400_000):
    z = RNG.standard_normal((n, df + 1))
    t = z[:, 0] / np.sqrt((z[:, 1:] ** 2).sum(1) / df)
    return float(np.quantile(t, q))


def power_paired(delta, sd, n, alpha=0.05, sims=40_000):
    if sd <= 0:
        return 1.0
    tc = t_crit(n - 1, 1 - alpha / 2)
    x = RNG.normal(delta, sd, (sims, n))
    t = x.mean(1) / (x.std(1, ddof=1) / np.sqrt(n))
    return float((np.abs(t) > tc).mean())


def power_tost(margin, sd, n, alpha=0.05, sims=40_000):
    """Power of two one-sided tests when the true difference is 0."""
    if sd <= 0:
        return 1.0
    tc = t_crit(n - 1, 1 - alpha)
    x = RNG.normal(0.0, sd, (sims, n))
    se = x.std(1, ddof=1) / np.sqrt(n)
    m = x.mean(1)
    return float((((m + margin) / se > tc) & ((margin - m) / se > tc)).mean())


def seeds_needed(fn, *args, target=0.8, n_max=60):
    for n in range(N_SEEDS, n_max + 1):
        if fn(*args, n) >= target:
            return n
    return None


def grid_analysis(runs, rate, marks):
    grid = [r for r in runs if r["world"] == "main" and r["rate"] == rate]
    inits = sorted({r["init"] for r in grid})
    orders = sorted({r["order"] for r in grid})
    by = {(r["init"], r["order"]): r for r in grid}
    if len(inits) < 2 or len(orders) < 2 or any((i, o) not in by for i in inits for o in orders):
        return {"complete": False, "runs": len(grid)}
    out = {"complete": True, "inits": inits, "orders": orders, "marks": {}}
    for mark in marks:
        y = np.array([[eff(by[i, o], mark, "XI") for o in orders] for i in inits])
        # order-noise null: same initialization, different permutation
        diffs = [y[a, j] - y[a, k] for a in range(len(inits)) for j in range(len(orders)) for k in range(j + 1, len(orders))]
        diffs = np.array(diffs)
        out["marks"][mark] = {"xi_effect_pp": y.tolist(), "mean": float(y.mean()), "components": two_way(y),
                              "null_diffs": diffs.tolist(), "null_sd": float(diffs.std(ddof=1)),
                              "null_abs_p95": float(np.quantile(np.abs(diffs), 0.95))}
    prim = out["marks"][PRIMARY]
    sd = prim["null_sd"]
    out["power"] = {"paired_sd_pp": sd, "power_5pp_n10": power_paired(MIN_EFFECT, sd, N_SEEDS),
                    "seeds_for_0.8": seeds_needed(power_paired, MIN_EFFECT, sd)}
    eq = {}
    for p in DETERMINED:
        y = np.array([[acc(by[i, o], PRIMARY, p) * 100 for o in orders] for i in inits])
        d = np.array([y[a, j] - y[a, k] for a in range(len(inits)) for j in range(len(orders))
                      for k in range(j + 1, len(orders))])
        s = float(d.std(ddof=1))
        eq[p] = {"paired_sd_pp": s, "tost_power_n10": power_tost(EQUIV, s, N_SEEDS),
                 "seeds_for_0.8": seeds_needed(power_tost, EQUIV, s)}
    out["equivalence"] = eq
    return out


def references(runs, marks):
    """Mean and SD per world and rate of the quantities used by the section 5.3 labels."""
    cells = defaultdict(list)
    for r in runs:
        cells[(r["world"], r["rate"])].append(r)
    out = {}
    for (w, rate), rs in sorted(cells.items()):
        cell = {}
        for mark in marks:
            q = {"p_R": [r["evals"][mark]["probes"]["R"]["p"] * 100 for r in rs],
                 "X_effect": [eff(r, mark, "X") for r in rs],
                 "XI_effect": [eff(r, mark, "XI") for r in rs],
                 "XK-heldout_effect": [eff(r, mark, "XK-heldout") for r in rs],
                 "XS_effect": [eff(r, mark, "XS") for r in rs]}
            cell[mark] = {k: {"mean": float(np.mean(v)), "sd": float(np.std(v, ddof=1)) if len(v) > 1 else None,
                              "n": len(v)} for k, v in q.items()}
        out[f"{w}-{rate}"] = cell
    return out


def report(res, path):
    L = ["# K1 pilot analysis", "", f"Runs: {res['runs']}. Primary point {PRIMARY}; gate {GATE:.0%}.", ""]
    L += ["## Competence", "", "| Run | End of D | C = 20% | min accuracy at C = 20% |", "|---|---|---|---|"]
    for n, row in res["competence"].items():
        a = row[PRIMARY]["accuracy"]
        lo = min(a, key=a.get)
        L.append(f"| {n} | {'pass' if row[END_D]['pass'] else 'fail'} | {'pass' if row[PRIMARY]['pass'] else 'fail'}"
                 f" | {lo} {a[lo]:.3f} |")
    L += ["", "## Rule plateau (R and O stay ≥ gate)", ""]
    L += [f"- {n}: {v['first_stable']} ({'before' if v['before_50pct'] else 'not before'} 50% of D)"
          for n, v in res["plateau"].items()]
    for rate, g in res["grid"].items():
        L += ["", f"## Order-noise grid, {rate}", ""]
        if not g["complete"]:
            L.append(f"Incomplete ({g['runs']} runs).")
            continue
        for mark, m in g["marks"].items():
            c = m["components"]
            L.append(f"- {mark}: XI leak mean {m['mean']:.1f} pp; SD init {c['init'] ** .5:.1f}, order "
                     f"{c['order'] ** .5:.1f}, residual {c['residual'] ** .5:.1f} pp; null SD {m['null_sd']:.1f}, "
                     f"|null| p95 {m['null_abs_p95']:.1f} pp")
        p = g["power"]
        L += ["", f"Power for {MIN_EFFECT:g} pp, n = {N_SEEDS}: {p['power_5pp_n10']:.2f} (paired SD "
              f"{p['paired_sd_pp']:.1f} pp); seeds for 0.8: {p['seeds_for_0.8']}.", ""]
        L += ["| Determined probe | paired SD (pp) | TOST power ±2 pp, n = 10 | seeds for 0.8 |", "|---|---|---|---|"]
        L += [f"| {k} | {v['paired_sd_pp']:.2f} | {v['tost_power_n10']:.2f} | {v['seeds_for_0.8']} |"
              for k, v in g["equivalence"].items()]
    L += ["", "## Reference values at C = 20% (mean ± SD, pp)", "",
          "| Cell | n | p_R | X effect | XI effect | XK-heldout effect | XS effect |", "|---|---|---|---|---|---|---|"]
    for cell, v in res["references"].items():
        q = v[PRIMARY]
        f = lambda k: f"{q[k]['mean']:.1f}" + (f" ± {q[k]['sd']:.1f}" if q[k]["sd"] is not None else "")
        L.append(f"| {cell} | {q['p_R']['n']} | {f('p_R')} | {f('X_effect')} | {f('XI_effect')} | "
                 f"{f('XK-heldout_effect')} | {f('XS_effect')} |")
    Path(path).write_text("\n".join(L) + "\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    runs = load(a.runs)
    marks = [END_D, "C001", "C002", "C005", "C010", PRIMARY]
    # N and F have no conditioned exceptions, so X and XK-seen are not defined as competence there: main only
    res = {"runs": len(runs), "competence": competence([r for r in runs if r["world"] == "main"]), "plateau": plateau([r for r in runs if r["world"] == "main"]),
           "grid": {rate: grid_analysis(runs, rate, marks) for rate in ("r05", "r01")},
           "references": references(runs, marks)}
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "pilot-analysis.json").write_text(json.dumps(res, indent=1))
    report(res, out / "pilot-analysis.md")
    print((out / "pilot-analysis.md").read_text())


if __name__ == "__main__":
    main()
