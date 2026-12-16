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

## Results (2026-12-14, 19:35)

Everything above was committed (`a8c8f3a`) before the models were run, and the files and data sets were unchanged at evaluation time. Step 50,000, seed 100, 4,000 trajectories per depth. Intervals are 95% over trajectories and do not cover variation between training seeds.

| Location accuracy | Depth 4 | Depth 5 | Depth 6 | Mean |
|---|---:|---:|---:|---:|
| **POTATO-B** | 93.5 ± 0.8% | 87.6 ± 1.0% | 82.4 ± 1.2% | **87.8%** |
| predicted | 92% | 80% | 65% | 79% |
| **POTATO-A** | 56.8 ± 1.5% | 54.3 ± 1.5% | 54.0 ± 1.5% | **55.0%** |
| predicted | 70% | 55% | 45% | 57% |
| Best single rule (every attempt succeeds) | 51.5% | 51.7% | 50.6% | 51.3% |

| Same trajectories | POTATO-A | POTATO-B |
|---|---:|---:|
| Shallow control, depth 1 to 3 | 73.5% to 74.9% | 98.5% to 98.7% |
| Deep item that changed place | 45.2% to 47.6% | 82.4% to 93.3% |
| Deep item that never changed place | 78.0% to 81.0% | 82.4% to 94.0% |
| S0 validation, for reference | 93.1% | 100.0% |

### Reading

- **POTATO-B: partial generalization**, by the criteria fixed in advance, at 87.8% against a limit of 90%. The shallow control is above 95%, so the loss belongs mostly to depth. It falls by about 5 to 6 points per extra hop.
- **POTATO-A: little evidence beyond shortcuts.** Its shallow control is far below 95%, so the low deep score cannot be blamed on depth alone: deeper nesting around an item already hurts it on questions of trained depth.
- The number of actions makes little difference for either model.

### Limits

- One training seed per arm.
- POTATO-B does about 5.4 times the arithmetic. POTATO-C and the generic baselines have not been trained, so this does not show that binding workspaces to entities is the cause, nor that a generic model would do worse.
- It does not count as evidence for the official hypotheses, and it does not change the closed decisions.

## Later diagnostics (2026-12-14, 21:40)

Same exploratory sets, frozen weights. Files: `rounds-*`, `chain-*`, `length-*` and `history/`.

### Rounds changed at test time

Location accuracy, POTATO-B. The model was trained with 8 update and 8 decoder rounds.

| Decoder rounds, updates as trained | 1 | 2 | 4 | **8** | 12 | 16 | 24 |
|---|---:|---:|---:|---:|---:|---:|---:|
| S0 | 13.8% | 67.6% | 99.9% | 100.0% | 100.0% | 99.9% | 99.2% |
| Depth 4 | 13.2% | 23.5% | 86.2% | 93.4% | 93.3% | 93.0% | 90.8% |
| Depth 5 | 13.2% | 22.3% | 58.6% | 86.4% | 87.0% | 86.7% | 85.5% |
| Depth 6 | 12.6% | 22.1% | 58.9% | 81.6% | 83.1% | 83.5% | 84.1% |
| Cross-entropy, depth 6 | 3.20 | 3.04 | 2.13 | 1.32 | 1.10 | 0.93 | 0.73 |

| Update rounds, decoder as trained | 1 | 2 | 4 | **8** | 12 | 16 | 24 |
|---|---:|---:|---:|---:|---:|---:|---:|
| S0 | 35.8% | 51.5% | 79.3% | 100.0% | 98.7% | 67.3% | 29.5% |
| Depth 6 | 33.4% | 44.9% | 71.5% | 81.6% | 75.6% | 48.4% | 28.3% |

- With 2 decoder rounds, POTATO-B answers depth 1 (99.6%) but not depth 3 (25.8%). With 4 it answers up to depth 4 well. This fits a decoder that follows parents at query time, about one hop per round, and suggests that the update keeps direct parents rather than final locations.
- Beyond 8 decoder rounds, accuracy at depths 4 to 6 changes by at most 2.5 points, while cross-entropy falls. The number of decoder rounds is therefore not the main limit at these depths.
- The update works only with the number of rounds it was trained with. That is a property of the learned update, not evidence about depth.
- POTATO-A gains more from extra decoder rounds: 54.0% to 62.4% at depth 6 with 24 rounds, while S0 falls from 93.2% to 91.0%.

### POTATO-B during training

Exploratory depth sets, location accuracy. **Not used to choose any checkpoint.**

| Step | 5k | 10k | 15k | 20k | 25k | 30k | 35k | 40k | 45k | 50k |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Depth 4 | 74.7% | 88.0% | 90.6% | 90.1% | 90.6% | 91.1% | 92.5% | 93.5% | 93.4% | 93.4% |
| Depth 6 | 75.1% | **87.3%** | 83.3% | 80.8% | **75.1%** | 75.1% | 77.5% | 80.7% | 81.6% | 81.6% |
| Cross-entropy, depth 6 | 0.65 | **0.39** | 0.75 | 0.97 | 1.24 | 1.36 | 1.35 | 1.32 | 1.26 | 1.32 |
| Shallow control, depth 6 sets | 65.5% | 89.3% | 96.2% | 96.9% | 97.6% | 98.3% | 98.6% | 98.8% | 98.7% | 98.8% |

Depth 6 was best at 10,000 steps and then fell by 12 points while everything at trained depths kept improving. This is the pattern expected if the model learns a training-specific rule over time, such as the depth limit in `limit-oracle.md`, but this run alone does not show the cause.
