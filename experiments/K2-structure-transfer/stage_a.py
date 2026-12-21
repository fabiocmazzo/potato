"""K2 stage A: does BIND learn its world, and does BROKEN stay at the level of shortcuts? Rule fixed beforehand in
docs/kindergarten/k2-minimal-design.md, section 10. Phase 1 only; no TinyStories is trained or scored.

uv run --group x001 python experiments/K2-structure-transfer/stage_a.py
"""
import json
import subprocess
import sys
from pathlib import Path

HERE, SEED = Path(__file__).parent, 100
BIND_MIN, BROKEN_MAX = 0.95, 0.42


def attempt(steps):
    got = {}
    for arm in ("BIND", "BROKEN"):
        out = Path("runs/K2") / f"stageA-{arm}-s{SEED}-p{steps}"
        print(f"== {arm}, {steps} steps", flush=True)
        subprocess.run([sys.executable, str(HERE / "train.py"), "--arm", arm, "--seed", str(SEED), "--p1_steps", str(steps),
                        "--only_phase1", "--out", str(out)], check=True)
        rows = [json.loads(x) for x in open(out / "log.jsonl")]
        last = [r for r in rows if "questions" in r][-1]
        assert last["step"] == steps
        got[arm] = last["questions"][arm.lower()]
    return {"steps": steps, **got, "bind_ok": got["BIND"]["all"] >= BIND_MIN, "broken_ok": got["BROKEN"]["all"] <= BROKEN_MAX}


tries = [attempt(1000)]
if not tries[0]["bind_ok"]:
    print("== BIND below 95%: the one further attempt", flush=True)
    tries.append(attempt(3000))
res = {"pass": tries[-1]["bind_ok"] and tries[-1]["broken_ok"], "limits": [BIND_MIN, BROKEN_MAX], "attempts": tries}
out = Path("results/K2/stage-a")
out.mkdir(parents=True, exist_ok=True)
(out / "stage-a.json").write_text(json.dumps(res, indent=1))
print(json.dumps(res, indent=1))
print("STAGE A", "PASS" if res["pass"] else "FAIL")
