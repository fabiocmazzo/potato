---
name: dataset-shortcuts
description: raw trajectories are nearly solvable by following MOVE alone, so queries are calibrated; refit after any generator change
type: gotcha
updated: 2026-12-15
---
Without calibration, a rule that follows `MOVE` and ignores every other action answers 92% of S0 location queries. `src/potato/calibration.json` holds the weights that remove this.

After changing `generate.py`, `world.py` or `heuristics.py`, run `potato.calibrate` and then `potato.gates` for each generator version (`v1`, `v2`; each has its own calibration file). Old weights still load without any error, but no longer match the data.

Do not raise `PER_RUN` to make generation faster without rerunning the gates. Trying every case of a run brought a shortcut back to 39.5%.

**Why:** a model can look good on this data without learning anything about interactions.
