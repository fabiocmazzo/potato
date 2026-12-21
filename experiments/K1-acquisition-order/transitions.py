"""When each competence is acquired, and XI before and after it (docs/kindergarten/k1-pilot-6m.md). Descriptive.

uv run python experiments/K1-acquisition-order/transitions.py --runs runs/K1-pilot/pilot-g3 --out results/K1/transitions-2m
"""
import argparse
import json
from pathlib import Path

import numpy as np

from pilot_analysis import NAME

WINDOW = 1000  # steps


def sustained(steps, values, thr, strict=True):
    """First step above thr that stays above it at every checkpoint of the next WINDOW steps.
    Returns (step or None, status, steps of later relapses)."""
    ok = [v > thr if strict else v >= thr for v in values]
    for i, s in enumerate(steps):
        if not ok[i]:
            continue
        inside = [j for j in range(i, len(steps)) if steps[j] <= s + WINDOW]
        if all(ok[j] for j in inside):
            covered = steps[-1] >= s + WINDOW
            return s, "sustained" if covered else "not confirmed", [steps[j] for j in range(i, len(steps)) if not ok[j]]
    return None, "never", []


def load(d):
    ev = [json.loads(x) for x in (d / "evals.jsonl").read_text().splitlines()]
    r = {"marks": [e["mark"] for e in ev], "steps": [e["step"] for e in ev]}
    for p in ("R", "O", "NF", "X", "XK-seen"):
        r[p] = [100 * e["probes"][p]["accuracy"] for e in ev]
    r["XI"] = [e["probes"]["XI"]["effect_pp"] for e in ev]
    if (d / "binding.jsonl").exists():
        b = [json.loads(x) for x in (d / "binding.jsonl").read_text().splitlines()]
        assert [x["step"] for x in b] == r["steps"], d
        r["BK"] = [100 * x["BK"]["pair_accuracy"] for x in b]
        r["BQ"] = [100 * x["BQ"]["pair_accuracy"] for x in b]
        r["BM"] = [x["BM"]["index_pp"] for x in b]
    return r


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    runs = {d.name: load(d) for d in sorted(Path(a.runs).iterdir()) if NAME.match(d.name) and (d / "done.json").exists()}
    L = ["# K1 competence transitions", "", "Steps of the first sustained crossing (95% for NF, R and O; 80% for BK "
         "pair accuracy). `?` = not confirmed within the run; – = never; (n) = later checkpoints back below.", "",
         "| Run | R | O | NF | BK | XI before NF | XI after NF | XI, end of C |", "|---|---|---|---|---|---|---|---|"]
    res = {}
    for n, r in runs.items():
        t = {p: sustained(r["steps"], r[p], 95) for p in ("R", "O", "NF")}
        if "BK" in r:
            t["BK"] = sustained(r["steps"], r["BK"], 80)
        s = t["NF"][0]
        xi = np.array(r["XI"])
        st = np.array(r["steps"])
        # D010 is left out of "before": no conditioned exception has been learned yet
        before = xi[(st < (s or 1e9)) & (st > 1000)]
        after = xi[st >= s] if s else np.array([])
        fmt = lambda p: "" if p not in t else "–" if t[p][0] is None else (
            f"{t[p][0]}{'?' if t[p][1] != 'sustained' else ''}{f' ({len(t[p][2])})' if t[p][2] else ''}")
        m = lambda v: f"{v.mean():.0f}" if len(v) else "–"
        L.append(f"| {n.replace('-lr0.0003', '')} | {fmt('R')} | {fmt('O')} | {fmt('NF')} | {fmt('BK')} | {m(before)} | "
                 f"{m(after)} | {xi[-1]:.0f} |")
        res[n] = {"transitions": t, "trajectory": r}
    L += ["", "## Trajectories", ""]
    for n, r in runs.items():
        L += [f"### {n}", "", "| | " + " | ".join(r["marks"]) + " |", "|---" * (len(r["marks"]) + 1) + "|"]
        L += [f"| {p} | " + " | ".join(f"{v:.0f}" for v in r[p]) + " |" for p in ("R", "O", "NF", "BK", "BQ", "BM", "XI") if p in r]
        L.append("")
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "transitions.json").write_text(json.dumps(res, indent=1))
    (out / "transitions.md").write_text("\n".join(L))
    print("\n".join(L[:6 + len(runs)]))


if __name__ == "__main__":
    main()
