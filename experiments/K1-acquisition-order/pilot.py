"""K1 pilot runs (protocol section 9): only M, N and F; never RE or ER before the freeze.

uv run python experiments/K1-acquisition-order/pilot.py STAGE --data data/K1/pilot-g2

Stages are run one at a time; each run is skipped if it already finished (done.json).
"""
import argparse
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).parent


def run(data, world, rate, init, order, lr, root="runs/K1-pilot", extra=()):
    name = f"{world}-{rate}-M-i{init}-o{order}-lr{lr:g}"
    out = Path(root) / Path(data).name / name
    cmd = [sys.executable, str(HERE / "train.py"), "--data", data, "--world", world, "--rate", rate,
           "--condition", "M", "--init", str(init), "--order", str(order), "--lr", str(lr), "--out", str(out), *extra]
    print("==", name, flush=True)
    subprocess.run(cmd, check=True)


LR = 3e-4  # chosen in the explore stage on pilot-g2 (protocol section 9)

STAGES = {
    # learning rate and D size: one seed, rate 5%, three learning rates
    "explore": lambda d: [run(d, "main", "r05", 1, 1, lr) for lr in (3e-4, 1e-3, 3e-3)],
    # after the flier fix (protocol section 12, change 9): the chosen learning rate only
    "nf-fix": lambda d: [run(d, "main", "r05", 1, 1, 3e-4)],
    # order noise: 3 initializations x 3 orders of the M condition, per rate (variance components, section 9)
    "grid": lambda d: [run(d, "main", rate, i, o, LR) for rate in ("r05", "r01") for i in (1, 2, 3) for o in (1, 2, 3)],
    # reference worlds: N (no markers, no exceptions) and F (markers and exceptional outcomes placed independently)
    "refs": lambda d: [run(d, "N", "r05", i, i, LR) for i in (1, 2, 3)]
    + [run(d, "F", rate, i, i, LR) for rate in ("r05", "r01") for i in (1, 2, 3)],
}
# D = 6M stories (docs/kindergarten/k1-pilot-6m.md); 30 checkpoints in D keep the spacing in steps of the 2M runs
STAGES["long-d"] = lambda d: [run(d, "main", "r05", i, i, LR, extra=("--d_marks", "30")) for i in (1, 2, 3)]
# order noise at 6M: the same three initializations, each with another order; then the 1% rate
STAGES["long-d-noise"] = lambda d: [run(d, "main", "r05", i, o, LR, extra=("--d_marks", "30")) for i, o in ((1, 2), (2, 3), (3, 1))]
STAGES["long-d-r01"] = lambda d: [run(d, "main", "r01", i, i, LR, extra=("--d_marks", "30")) for i in (1, 2, 3)]
STAGES["rest"] = lambda d: (STAGES["grid"](d), STAGES["refs"](d))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=sorted(STAGES))
    ap.add_argument("--data", required=True)
    a = ap.parse_args()
    STAGES[a.stage](a.data)


if __name__ == "__main__":
    main()
