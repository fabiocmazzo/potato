---
name: generator-v1-depth-correlation
description: in V1 data every INSERT or TAKE that would pass depth 3 fails; V2 regimes (suffix -v2) remove it
type: gotcha
updated: 2026-12-15
---
`sample_action` in `src/potato/generate.py` checks the depth limit only for attempts that succeed. In V1 training data, all attempts whose result would be deeper than 3 therefore fail, and a model can learn "deep results are invalid".

**Why it matters:** about 80% of POTATO-B's errors at depths 4 to 6 match an oracle with that limit (one seed, exploratory). The user decided not to start the official experiment before this is resolved, and to keep V1 intact as a condition.

See `experiments/D000/exploratory/limit-oracle.md` and the plan in `generator-v2.md`.

Since 2026-12-15 the V2 regimes (`S0-v2`, `S5-6-v2`, …, `Regime.symmetric`) remove the limit before splitting successes from failures, with their own weights in `src/potato/calibration-v2.json`. V1 regimes keep their names and reproduce the frozen sets. A model trained on V1 data is a V1 condition; do not mix the two in one comparison.

**Outcome (2026-12-15, one seed):** POTATO-B trained on V2 no longer applies the narrow rule, but its accuracy at depths 4 to 6 is about the same (primary measure 78.1% on V1 against 76.8% on V2). The correlation shaped the errors, not their number. See the results section of `generator-v2.md`.
