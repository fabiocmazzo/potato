"""Exploratory: run a diagnostic with the V2 depth sets in place of the V1 ones.

uv run python experiments/D000/exploratory/eval_v2.py SCRIPT ARGS...   (SCRIPT: diagnose, limit_oracle, narrow_oracle)
"""
import runpy
import sys
from pathlib import Path

import potato.depth_report as depth_report

depth_report.PATH = "data/v2/diagnostic/depth-{}.npz"
script = Path(__file__).with_name(sys.argv[1] + ".py")
sys.argv = [str(script), *sys.argv[2:]]
sys.path.insert(0, str(script.parent))
runpy.run_path(str(script), run_name="__main__")
