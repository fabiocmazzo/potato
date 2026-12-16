# Plan: generator V2 and a V1 against V2 comparison

**Status: plan, 2026-12-14. Nothing here is implemented, and no training is started.** V1 stays as it is, including its data, checkpoints, results and criteria.

## Correction

V1 removes valid attempts whose result would be deeper than the limit and keeps failing ones. V2 applies the same test to both:

> Discard a candidate, whether it would succeed or fail, if applying its effect would leave some entity of the moved subtree deeper than the limit and deeper than it was.

- The effect is computed with `World.force`, without checking preconditions.
- An `INSERT` of an item into something inside it would create a cycle, so its depth is undefined. Such attempts are kept: they are always invalid under the true rules.
- `MOVE` and `OBSERVE` are not affected.
- The rule uses the limit of each regime, so S5 (limit 6) changes as well. V1 has the same flaw there beyond depth 6.

**What this does not do.** V2 shows no attempt beyond the limit. It removes the evidence *for* a limit and adds none against it. A model may still behave as if there were one. That is the extrapolation D000 wants to measure.

## Audit before any use

1. The four original gates, with their original limits, after refitting the calibration weights.
2. **New, gate 5:** no attempt beyond the limit in 100,000 trajectories, whether it succeeds or fails, other than cycles.
3. **New, gate 6:** L-create and the true oracle agree on all training data, as in V1, *and* the limit is never exercised by a failing attempt.
4. Success rate by action and by resulting depth, published next to V1. No cell of the training data should be always valid or always invalid, unless the rules imply it. Each exception is listed with its reason.
5. Same comparison for other attributes: number of contents, depth of the target, and whether the item was moved before. This flaw was not found by the original gates, so others may exist.

## Comparison

| | Trained on V1 | Trained on V2 |
|---|---|---|
| POTATO-B, seed 100 | done | to be trained: same architecture, steps, optimizer and seed |

Both are tested on the same frozen sets: the existing V1 depth sets, new V2 depth sets, and the single-action cases of `validity.md`.

**Primary measure:** accuracy at depths 4 to 6 where L-create and the true oracle differ, on the V1 depth sets. **Secondary:** accuracy where they agree; acceptance of valid `INSERT` and `TAKE` with result 4 from states within depth 3; S0; length.

**Reading**

| V2 against V1, where the oracles differ | Where they agree | Meaning |
|---|---|---|
| Clearly higher | Similar | The correlation caused much of the loss |
| Similar | Similar | The model sets the limit by itself, or cannot compute deep actions |
| Higher | Higher | V2 helps in general, which is not specific to the limit |

**One seed is not enough.** The same seed does not make the runs a matched pair, because the data differ. The first run only says whether the effect is large. A claim needs at least three seeds per condition, so two more on V1 as well.

**Cost:** one POTATO-B run takes about 2.6 hours on the local GPU. Building 2 million trajectories was estimated at 3 to 4.5 hours of CPU, and recalibration comes on top.

## Decisions still open

1. Whether the official experiment uses V2 only, or V1 and V2 as two conditions.
2. Whether predictions are fixed after the diagnostics now running. They should be written before the V2 model is trained.

## Implementation (2026-12-15)

- `src/potato/generate.py`: `too_deep()` and a `symmetric` field on `Regime`. The V2 regimes have the V1 names with the suffix `-v2` (`S0-v2`, `S5-6-v2`, …). They draw from their own random streams, so V2 episodes are not paired with V1 episodes.
- With `symmetric`, candidates are filtered by `too_deep()` **before** they are split into successes and failures. Everything else is unchanged: half of the attempts succeed, failures break exactly one condition, and the focus rule is the same.
- V1 is untouched when `symmetric` is false. A test checks that the frozen `data/valid.npz` still reproduces row by row.
- Calibration: `uv run python -m potato.calibrate v2` writes `src/potato/calibration-v2.json`; `calibration.json` (V1) is not rewritten.
- Gates: `uv run python -m potato.gates results/D000/gates-v2.json v2` adds gate 5 (raw runs, `potato.audit`) and gate 6 (gate episodes).
- Audit items 4 and 5: `uv run python -m potato.audit v1|v2 OUT.json` gives success rates by action and by resulting depth, number of contents, target depth and whether the item was moved before, and lists cells with at least 100 attempts that always or never succeed.
- No V2 training data is built yet.

## Audit results (2026-12-15)

Calibration of the 90 V2 cells took 47 minutes. Acceptance rates are close to V1 cell by cell (lowest 0.18%).

**Gates.** Gates 1, 2, 4, 5 and 6 passed on the first run. Gate 3 failed only because the code excluded the W0 regime by the name `"W0"`, which missed `W0-v2`. In W0 nothing fails, so `assume_success` is exact there, and V1 never applied this gate to W0. The exclusion now uses `regime.attempts`, and the gates were run again (`results/D000/gates-v2.json`).

| Regime | Best shortcut V2 / V1 | Best partial tracker V2 / V1 | Combined shortcuts V2 / V1 |
|---|---:|---:|---:|
| S0 | 27.2% / 26.6% | 50.6% / 51.4% | 41.1% / 40.0% |
| S5-4 | 27.9% / 27.9% | 50.3% / 51.2% | 46.2% / 43.1% |
| S5-6 | 28.0% / 28.4% | 52.0% / 51.4% | 50.2% / 49.7% |

**Attempts beyond the limit in raw runs (100,000 S0 runs; 10,000 for the other regimes).** V1, S0: 194,288, all failing (`INSERT` 113,326; `TAKE` 50,290; `REMOVE` 22,258; `GIVE` 8,414). V2: none, in every regime.

**Cells that always or never succeed** (at least 100 attempts; `results/D000/exploratory/audit-v1.json`, `results/D000/audit-v2.json`).

- V1, S0: `INSERT` with result at depth 4 never succeeds (45,587 attempts). This is the flaw.
- What remains in V2 follows from the rules, and is also present in V1:
  - `INSERT` that would create a cycle never succeeds.
  - `REMOVE` from a container at the limit never succeeds: its contents would be beyond the limit, so they cannot exist.
  - `INSERT` into a container at the limit never succeeds. In V2 every such attempt is a cycle, as the counts show (35,207 against 35,207 in S0). A model could still learn "never insert into a container at the limit" instead of the cycle rule, because the two cannot be told apart in the data. Any generator with a depth limit has this property.

**Number of contents.** In V1, `INSERT` of an item with three or more contents succeeded 11.8% of the time against 40.7% for an empty item. In V2: 23.2% against 37.8%. The gap is smaller but still there. A likely reason, not yet checked, is that an item with more contents offers more targets that would create a cycle. These rates are not conditioned on validity, so they do not show a hidden rule by themselves.

## Predictions for POTATO-B trained on V2, seed 100 (registered 2026-12-15, before any V2 model is trained)

Same architecture, steps, optimizer, batch and seed as the V1 run. Measured at step 50,000. "V1 sets" are the existing exploratory depth sets; "V2 sets" are `data/v2/diagnostic/depth-{4,5,6}.npz`.

| Quantity | V1 model (observed) | V2 model (prediction) |
|---|---:|---:|
| S0 location, own validation set | 100% | 99% or more |
| Depths 4 to 6, V1 sets, mean | 87.7% | 91% |
| Accuracy where L-create and the truth differ, V1 sets (primary) | 78.1% | 86% |
| Accuracy where they agree, V1 sets | 96.8% | 96% |
| Errors matching L-contents, V1 sets | 60.8% | 35% |
| Valid `INSERT` dc=2, h=1 accepted (validity.md) | 33.5% | 70% |
| Valid `INSERT` dc=3, h=1 accepted | 16.5% | 55% |
| Valid `INSERT` dc=3, h=0 accepted | 96.5% | 96% |

**Reasoning.** V2 removes the evidence for the limit but adds none against it, so the narrow rule should weaken without vanishing. I expect most of the gain where the oracles differ, and little change where they agree.

**Reading, decided now.** With one seed:

- A gain of 5 points or more on the primary measure is a large effect worth replicating.
- A gain under 2 points means the correlation in the data is not the main cause of the errors.
- Anything in between is unclear.

No claim is made without at least three seeds per condition.

## Results: POTATO-B trained on V2, seed 100 (2026-12-15)

Training took 9,857 s (2.74 h) and reached 100% on its own S0 validation set. Results are in `results/D000/exploratory/v2/`. The evaluation helper `eval_v2.py` swaps the depth sets. A first run of the narrow oracle on V2 sets stored both models under the same arm name, so one overwrote the other. Each model was therefore run again into its own file.

| Quantity | V1 model | V2 model | Prediction |
|---|---:|---:|---:|
| Accuracy where L-create and the truth differ, V1 sets (**primary**) | 78.1% | **76.8%** | 86% |
| Depths 4 to 6, V1 sets, mean | 87.7% | 83.9% | 91% |
| Accuracy where they agree, V1 sets | 96.8% | 90.7% | 96% |
| Errors matching L-contents, V1 sets | 60.8% | 23.7% | 35% |
| Errors matching none of the oracles | 16.4% | 41.9% | |
| Valid `INSERT` dc=2, h=1 accepted | 33.5% | **99.0%** | 70% |
| Valid `INSERT` dc=3, h=1 accepted | 16.5% | **92.0%** | 55% |
| Valid `INSERT` dc=3, h=0 accepted | 96.5% | 92.5% | 96% |
| Depths 4 to 6, V2 sets, mean | 88.4% | 84.1% | |

**Other changes in the single-action test**

- The V2 model accepts more invalid `INSERT`s with a deep result: 9.5% and 11.0% at results 4 and 5, against 0.5% for the V1 model.
- It also locates an item worse when the deep state is given in the initial facts: 67.5% against 97.0% at depth 4.

**Training history** on V1 sets, mean accuracy at depths 4 to 6:

| Step | 5k | 10k | 15k | 20k | 25k | 30k | 35k | 40k | 45k | 50k |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| V1 model | 74.7 | 87.0 | 86.5 | 85.1 | 82.4 | 82.7 | 84.7 | 86.5 | 87.2 | 87.1 |
| V2 model | 84.0 | 78.3 | 84.2 | 82.5 | 77.8 | 82.8 | 82.1 | 85.9 | 84.7 | 83.9 |

### Reading, by the criterion registered before training

- **The primary measure changed by -1.3 points, under the 2-point threshold.** The correlation in V1 data is not the main cause of POTATO-B's errors at depths 4 to 6.
- **It did set the form of those errors.** The narrow rule is gone: valid deep `INSERT`s of containers with contents are accepted at 82% to 99%. The V2 model makes other errors instead. It accepts invalid deep `INSERT`s, reads deep given states worse, and its errors more often match no oracle. The total is about the same.
- **Both histories move by up to 9 points between checkpoints 5,000 steps apart.** The 3 to 4 point difference in mean accuracy between the two models is within that range. It is not evidence that V2 data is worse.
- One seed per condition. A claim needs at least three.
