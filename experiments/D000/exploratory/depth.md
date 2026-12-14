# Exploratory: a first look at unseen depths

**Status: exploratory. Written on 2026-12-14, before any model was run at depths 4 to 6.** It looks at the question of D000 early, because a complete failure would change the project before about 290 GPU hours are spent.

## Why it needs rules

Seeing this result can influence every decision still open. Therefore:

1. The open decisions of the D000 protocol are closed first, and the date is recorded there.
2. The official S5 set is not generated or used. This set has its own random stream, `exploratory-depth`, with the same generator and calibration: 4,000 trajectories for each of depths 4, 5 and 6.
3. Only the last checkpoints (step 50,000) of the pilot runs are evaluated: POTATO-A and POTATO-B, seed 100. Seed 100 is never used officially.
4. The result is reported whatever it is. It cannot count as evidence for the official hypotheses: there is one seed per arm.

## Measures

Location accuracy per depth and its unweighted mean; the shallow control query on the same trajectories; items that moved and items that did not; number of actions; container and holder without `NONE`; and the simple rules on the same cases.

## How it will be read

| Result (mean over depths 4, 5, 6) | Reading |
|---|---|
| 90% or more | The learned rule extends beyond the training depths |
| 60% to 90% | Partial: see where it falls with depth |
| Below 60% | Little evidence beyond combined shortcuts, which reach 43% to 50% |

If the shallow control is below 95%, a low deep score cannot be blamed on depth alone.

## Predictions

| | Depth 4 | Depth 5 | Depth 6 |
|---|---:|---:|---:|
| POTATO-B | 92% | 80% | 65% |
| POTATO-A | 70% | 55% | 45% |

These are judgements. A drop with depth is expected because training gives no reason to apply the rule more often than three times.

## Reproduce

```
uv run python -m potato.depth_report build
uv run python -m potato.depth_report runs/pilot-POTATO-B-s100/last.pt results/D000/exploratory/depth-POTATO-B-s100-050000.json
```
