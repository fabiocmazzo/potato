"""K2-E analysis, written before the runs. Reading rules and predictions: docs/kindergarten/k2e-protocol.md.

python experiments/K2E-structure-transfer/analyse_e.py [--runs runs/K2E] [--out results/K2E]
"""
import argparse
import json
from pathlib import Path

import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("--runs", default="runs/K2E")
ap.add_argument("--out", default="results/K2E")
a = ap.parse_args()
LAST, SEEDS, SHORTCUT, BROKEN_REF = (2600, 2800, 3000), (1, 2, 3), 0.59, 0.42


def read(arm, seed):
    d = Path(a.runs) / f"{arm}-s{seed}"
    if not (d / "done.json").exists():
        return None
    rows = [json.loads(x) for x in open(d / "log.jsonl")]
    ev = {r["step"]: r for r in rows if "pairs" in r}
    q = [r for r in rows if "questions" in r]
    cells = [c for c in ev[3000]["pairs"] if c != "mean"]
    fam = {f: float(np.mean([ev[s]["pairs"][c]["accuracy"] for s in LAST for c in cells if c.startswith(f + "-")]))
           for f in ("own", "give", "where", "move")}
    return {"binding": float(np.mean([ev[s]["pairs"]["mean"]["accuracy"] for s in LAST])), "families": fam,
            "natural": float(np.mean([ev[s]["natural"]["balanced_accuracy"] for s in LAST])),
            "valid_loss": ev[3000]["valid_loss"], "acquisition": q[-1]["questions"] if q else None,
            "retention": {r["step"]: {s: v["all"] for s, v in r["retention"].items()} for r in rows if "retention" in r},
            "trajectory": {s: {"binding": r["pairs"]["mean"]["accuracy"], "natural": r["natural"]["balanced_accuracy"],
                               "valid_loss": r["valid_loss"]} for s, r in ev.items()}}


runs = {arm: {s: r for s in SEEDS if (r := read(arm, s))} for arm in ("BIND", "BROKEN", "TEXT")}
assert all(len(runs[x]) == 3 for x in ("BIND", "BROKEN")), "the six registered runs are not all finished"


def contrast(x, y, key):
    d = [runs[x][s][key] - runs[y][s][key] for s in SEEDS]
    return {"per_seed": d, "mean": float(np.mean(d)), "sd": float(np.std(d, ddof=1))}


main = {k: contrast("BIND", "BROKEN", k) for k in ("binding", "natural", "valid_loss")}
fam = {x: {f: float(np.mean([runs[x][s]["families"][f] for s in SEEDS])) for f in ("own", "give", "where", "move")}
       for x in ("BIND", "BROKEN")}
ret = {s: r["retention"] for s, r in runs["BIND"].items()}
half = {}
for s, r in ret.items():
    level = BROKEN_REF + (r[0]["bind"] - BROKEN_REF) / 2
    half[s] = next((k for k in sorted(r) if r[k]["bind"] < level), None)
curve = {k: float(np.mean([r[k]["bind"] for r in ret.values()])) for k in sorted(ret[1])}
low = ("own", "give", "where")
pred = {
    "E1": all(0.85 <= r["acquisition"]["bind"]["all"] <= 0.93 for r in runs["BIND"].values())
          and all(r["acquisition"]["broken"]["all"] <= 0.42 for r in runs["BROKEN"].values()),
    "E3": -0.01 <= main["binding"]["mean"] <= 0.05,
    "E4": all(fam[x][f] < 0.55 for x in fam for f in low),
    "E5": abs(main["natural"]["mean"]) < 0.01,
    "E6": abs(main["valid_loss"]["mean"]) < 0.01,
    "E7": all(r[3000]["bind"] < SHORTCUT for r in ret.values()),
    "E8": all(h is not None and h <= 200 for h in half.values()),
}
signal = all(d > 0 for d in main["binding"]["per_seed"]) and main["binding"]["mean"] >= 0.05 and main["natural"]["mean"] > 0
pred["E2"] = not signal
res = {"signal": signal, "retained": curve[3000] > SHORTCUT, "floor": all(abs(fam[x][f] - 0.5) <= 0.02 for x in fam for f in low),
       "bind_minus_broken": main, "families": fam, "half_life_step": half, "retention_bind_mean": curve}
if len(runs["TEXT"]) == 3:
    res["bind_minus_text"] = {k: contrast("BIND", "TEXT", k) for k in main}
    t = res["bind_minus_text"]
    pred["E9"] = t["valid_loss"]["mean"] > 0.02 and abs(t["binding"]["mean"]) <= 0.03
res["predictions_hold"], res["runs"] = dict(sorted(pred.items())), runs
out = Path(a.out)
out.mkdir(parents=True, exist_ok=True)
(out / "k2e.json").write_text(json.dumps(res, indent=1))
print(json.dumps({k: v for k, v in res.items() if k != "runs"}, indent=1))
