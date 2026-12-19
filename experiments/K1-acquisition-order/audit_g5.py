"""G5 (determined coverage) on a full data set, streaming, for sets too large for audit.py (protocol section 8).

The counting rules and the criterion (>= 200 per kind at 1%, for X and XK-seen, D only) are the ones in audit.py;
only the reading is streamed. R and NF coverage are reported as well, without a criterion.

uv run python experiments/K1-acquisition-order/audit_g5.py --data data/K1/pilot-g3 --out results/K1/pilot-g3-g5
"""
import argparse
import collections
import json
import sys
from pathlib import Path

from audit import ELIG, FLIER_KINDS, designated  # noqa: E402
import checker as ch  # noqa: E402

MIN_COV = 200


def coverage(path):
    cov = collections.defaultdict(collections.Counter)
    errors = 0
    with open(path) as f:
        for line in f:
            toks = line.split()
            p, m = ch.check_story(toks, "main")
            if p is None or m is None:
                errors += 1
                continue
            d = designated(m)
            dk = p["names"][d["name"]]
            if m["marked"]:
                a = dk
                for e in m["events"]:
                    if e["action"] and e["name"] == d["name"] and e["action"] == ch.FLIPS[a]:
                        cov["X"][a] += 1
                        break
                seen_b = {e["kind"] for e in m["events"] if e["action"] and e["name"] != d["name"]
                          and e["kind"] in ch.FLIPS and e["kind"] != a and e["action"] == ch.FLIPS[e["kind"]]}
                if seen_b:
                    cov["XK-seen"][a] += 1
            else:
                for e in m["events"]:
                    if e["action"] and e["name"] == d["name"] and e["action"] == ch.FLIPS.get(dk):
                        cov["R"][dk] += 1
                        break
            for e in m["events"]:
                if e["action"] == "throw" and e["kind"] in FLIER_KINDS:
                    cov["NF"][e["kind"]] += 1
    return {k: dict(v) for k, v in cov.items()}, errors


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    data, out = Path(a.data), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    res = {"data": str(data), "criterion": f">= {MIN_COV} per kind at r01 for X and XK-seen, D only"}
    for tag in ("r01", "r05"):
        res[tag], res[f"{tag}_parse_failures"] = coverage(data / f"D-main-{tag}.txt")
        print(tag, json.dumps(res[tag]), flush=True)
    res["pass"] = all(res["r01"].get(k, {}).get(kind, 0) >= MIN_COV for k in ("X", "XK-seen") for kind in ELIG)
    (out / "g5.json").write_text(json.dumps(res, indent=1))
    print("G5", "PASS" if res["pass"] else "FAIL", flush=True)
    sys.exit(0 if res["pass"] else 1)


if __name__ == "__main__":
    main()
