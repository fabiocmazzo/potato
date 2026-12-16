"""Summarize results/D000/exploratory/v2-audit/v2-audit.json into tables. See v2-audit.md.

uv run python experiments/D000/exploratory/v2_audit_report.py results/D000/exploratory/v2-audit
"""
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np

from potato.calibrate import PARTIAL_LIMIT, PATHS, CHANCE
from potato.heuristics import PARTIAL_TRACKERS


def main(folder):
    folder = Path(folder)
    r = json.loads((folder / "v2-audit.json").read_text())
    M, out = r["metrics"], {}
    pct = lambda v: round(100 * v, 2)

    # ---- point 1 and stage 4: calibration prediction against what episode() produces
    p1 = {}
    for v, cells in r["cells"].items():
        names = r["rules"][v]
        k = len(names)
        target = np.array([PARTIAL_LIMIT if n in PARTIAL_TRACKERS else CHANCE for n in names])
        get = lambda s: np.array([c["means"][s] for c in cells.values()])
        pred, eff, allc = get("predicted"), get("effective"), get("all")
        built = r["built_data"][v]
        keys = sorted(cells)
        bmean = np.array([built[c]["means"] for c in keys if c in built])
        bn = np.array([built[c]["n"] for c in keys if c in built])
        tv, multi = [], []
        for c in cells.values():
            pats = c["patterns"]
            P = np.array([x[1] for x in pats.values()]); E = np.array([x[2] for x in pats.values()])
            tv.append(0.5 * np.abs(P / P.sum() - E / E.sum()).sum())
            a0, a1, a2 = c["accepted_per_run"]
            multi.append(a2 / (1 - a0))
        rules = {}
        for j, n in enumerate(names):
            rules[n] = {"target": pct(target[j]), "predicted": pct(pred[:, j].mean()), "effective": pct(eff[:, j].mean()),
                        "built_data": pct(bmean[:, j].mean()),
                        "effective_minus_predicted_max_cell": pct(np.abs(eff[:, j] - pred[:, j]).max()),
                        "built_minus_target_max_cell": pct(np.abs(bmean[:, j] - target[j]).max())
                        if n not in PARTIAL_TRACKERS else pct(max(0.0, (bmean[:, j] - target[j]).max()))}
        p1[v] = {"rules": rules,
                 "total_variation_predicted_vs_effective_patterns": {"mean": round(float(np.mean(tv)), 4),
                                                                      "max": round(float(np.max(tv)), 4)},
                 "share_of_productive_runs_with_two_or_more_acceptable_cases": {
                     "mean": round(float(np.mean(multi)), 4), "max": round(float(np.max(multi)), 4)},
                 "built_episodes_sampled": int(bn.sum())}
        stage = {}
        for j, m in enumerate(M):
            stage[m] = {"cut_all": round(float(allc[:, k + j].mean()), 4),
                        "episode_predicted": round(float(pred[:, k + j].mean()), 4),
                        "episode_effective": round(float(eff[:, k + j].mean()), 4),
                        "built_data": round(float(bmean[:, k + j].mean()), 4)}
        out.setdefault("stages_3_4", {})[v] = stage
    out["point_1"] = p1

    # ---- point 3: stages 1 and 2
    out["stages_1_2"] = r["stages_1_2"]

    # ---- point 2: what the V2 rule removes
    p2 = {}
    for v, f in r["point_2"].items():
        cand = Counter()
        for key, n in f["candidates"].items():
            kind, cond, h, d, what = key.split("/")
            cand[kind, cond, int(h), int(d), what] += n
        table = {}
        for (kind, cond, h, d, what), n in cand.items():
            if what != "eligible":
                continue
            rem2 = cand[kind, cond, h, d, "removed_by_v2_rule"]
            rem1 = cand[kind, cond, h, d, "removed_by_v1_rule"]
            if rem2 or rem1:
                table[f"{kind}/{cond}/height {h}/depth {d}"] = {"eligible": n, "removed_v2": rem2, "removed_v1": rem1,
                                                                 "share_removed_v2": round(rem2 / n, 4)}
        by_kind = Counter()
        for (kind, cond, h, d, what), n in cand.items():
            by_kind[kind, cond, what] += n
        summary = {f"{k}/{c}": {"eligible": by_kind[k, c, "eligible"], "removed_v2": by_kind[k, c, "removed_by_v2_rule"],
                                "removed_v1": by_kind[k, c, "removed_by_v1_rule"]}
                   for k, c, w in sorted(by_kind) if w == "eligible"}
        real = Counter()
        for key, n in f["realized"].items():
            kind, cond, h, d = key.split("/")
            real[kind, cond, "height 1+" if int(h) >= 1 else "height 0"] += n
        p2[v] = {"candidates_by_action_and_condition": summary, "candidates_removed_cells": table,
                 "realized_attempts": {"/".join(k): n for k, n in sorted(real.items())}}
    out["point_2"] = p2

    # ---- point 4: weights above the fitted top, convergence
    p4 = {}
    for v, cells in r["cells"].items():
        cases = sum(c["over"].get("cases", 0) for c in cells.values())
        above = sum(c["over"].get("above_top", 0) for c in cells.values())
        eff_mass = sum(c["over"].get("above_top_effective_mass", 0) for c in cells.values())
        tot_eff = sum(c["mass"]["effective"] for c in cells.values())
        built = r["built_data"][v]
        cal = json.loads(PATHS[v].read_text())
        s0 = {k: c for k, c in cal.items() if k.split("/")[0] == ("S0" if v == "v1" else "S0-v2")}
        thetas = [t for c in s0.values() for t in c["theta"]]
        p4[v] = {"above_top_share_of_candidates": round(above / cases, 6),
                 "above_top_share_of_effective_episodes": round(eff_mass / tot_eff, 6),
                 "above_top_share_of_built_episodes": round(sum(c["above_top"] for c in built.values())
                                                            / sum(c["n"] for c in built.values()), 6),
                 "fit_error_max": max(c["error"] for c in s0.values()),
                 "cells_with_error_at_or_above_0.001": sum(c["error"] >= 1e-3 for c in s0.values()),
                 "theta_at_minus_8": sum(abs(t + 8) < 1e-6 for t in thetas),
                 "theta_at_plus_8": sum(abs(t - 8) < 1e-6 for t in thetas),
                 "partial_theta_at_0": sum(abs(c["theta"][j]) < 1e-9 for c in s0.values()
                                           for j in range(6, 9)),
                 "acceptance_min": min(c["acceptance"] for c in s0.values()),
                 "acceptance_mean": round(float(np.mean([c["acceptance"] for c in s0.values()])), 4)}
    out["point_4"] = p4
    (folder / "summary.json").write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main(*sys.argv[1:])
