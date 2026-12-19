"""Runs the K2-E runs in the registered order, then the analysis. A run left unfinished by the machine is set aside
and starts again from zero.

uv run --group x001 python experiments/K2E-structure-transfer/run_e.py [--text]
"""
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).parent
RUNS = [("BIND", 1), ("BROKEN", 1), ("BROKEN", 2), ("BIND", 2), ("BIND", 3), ("BROKEN", 3)]
if "--text" in sys.argv:
    RUNS = [("TEXT", s) for s in (1, 2, 3)]
for n, (arm, seed) in enumerate(RUNS, 1):
    out = Path("runs/K2E") / f"{arm}-s{seed}"
    if (out / "log.jsonl").exists() and not (out / "done.json").exists():
        k = 1
        while (aside := out.with_name(f"{out.name}-interrupted-{k}")).exists():
            k += 1
        out.rename(aside)
        print("set aside", aside, flush=True)
    print(f"== {n}/{len(RUNS)} {arm}, seed {seed}", flush=True)
    subprocess.run([sys.executable, str(HERE / "train_e.py"), "--arm", arm, "--seed", str(seed), "--out", str(out)], check=True)
subprocess.run([sys.executable, str(HERE / "analyse_e.py")], check=True)
