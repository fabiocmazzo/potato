"""Analysis of the ENGLISH control, written before the runs. Rules: docs/kindergarten/k2e-english-protocol.md.

python experiments/K2E-structure-transfer/analyse_english.py [--runs runs/K2E] [--out results/K2E/english.json]
"""
import argparse
import json
from pathlib import Path

import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("--runs", default="runs/K2E")
ap.add_argument("--main", default="results/K2E/k2e.json")
ap.add_argument("--out", default="results/K2E/english.json")
a = ap.parse_args()
LAST, SEEDS, THREE, SHORTCUT = (2600, 2800, 3000), (1, 2, 3), ("own", "give", "where"), 0.59


def three(pairs):
    return float(np.mean([pairs[f"{f}-{d}"]["accuracy"] for f in THREE for d in (0, 3)]))


runs = {}
for s in SEEDS:
    d = Path(a.runs) / f"ENGLISH-s{s}"
    assert (d / "done.json").exists(), f"{d} is not finished"
    rows = [json.loads(x) for x in open(d / "log.jsonl")]
    ev = {r["step"]: r for r in rows if "pairs" in r}
    runs[s] = {"curve": {k: three(r["pairs"]) for k, r in ev.items()},
               "families": {f: float(np.mean([ev[k]["pairs"][f"{f}-{x}"]["accuracy"] for k in LAST for x in (0, 3)])) for f in (*THREE, "move")},
               "natural": float(np.mean([ev[k]["natural"]["balanced_accuracy"] for k in LAST])), "valid_loss": ev[3000]["valid_loss"],
               "acquisition": [r for r in rows if "questions" in r][-1]["questions"],
               "retention": {r["step"]: r["retention"] for r in rows if "retention" in r}}
end = {s: float(np.mean([r["curve"][k] for k in LAST])) for s, r in runs.items()}
curve = {k: float(np.mean([r["curve"][k] for r in runs.values()])) for k in sorted(runs[1]["curve"])}
S, peak = float(np.mean(list(end.values()))), max(curve.values())
learned = float(np.mean([r["acquisition"]["all"] for r in runs.values()])) >= 0.80
if S >= 0.60 and min(end.values()) >= 0.55:
    verdict = "SENSITIVE"
elif peak >= 0.60:
    verdict = "SENSITIVE BUT LOST"
elif S >= 0.55 or peak >= 0.55:
    verdict = "WEAK"
else:
    verdict = "INSENSITIVE" if learned else "INCONCLUSIVE (the world was not learned)"
main = json.loads(Path(a.main).read_text())["runs"]
ref = {x: {"three": float(np.mean([r["families"][f] for r in main[x].values() for f in THREE])),
           "valid_loss": float(np.mean([r["valid_loss"] for r in main[x].values()])),
           "natural": float(np.mean([r["natural"] for r in main[x].values()]))} for x in ("BIND", "BROKEN", "TEXT")}
loss = float(np.mean([r["valid_loss"] for r in runs.values()]))
pred = {"F1": all(r["acquisition"]["all"] >= 0.80 for r in runs.values()), "F2": curve[0] < 0.60, "F3": S < 0.60,
        "F4": S > ref["TEXT"]["three"], "F5": ref["TEXT"]["valid_loss"] < loss < ref["BIND"]["valid_loss"],
        "F6": all(r["retention"][3000]["all"] < SHORTCUT for r in runs.values())}
res = {"verdict": verdict, "three_families_end": end, "mean": S, "peak": peak, "curve": curve, "valid_loss": loss,
       "reference": ref, "predictions_hold": pred, "runs": runs}
Path(a.out).parent.mkdir(parents=True, exist_ok=True)
Path(a.out).write_text(json.dumps(res, indent=1))
print(json.dumps({k: v for k, v in res.items() if k != "runs"}, indent=1))
