# Exploratory: why are unmoved items hard?

**Exploratory analysis, not part of the D000 protocol.** It started after a result was seen: at 13,000 steps of pilot seed 100, POTATO-A answered 55.1% of S0 validation queries about items that never changed place, against 81.6% and 83.5% for items moved directly and indirectly.

Rules for this analysis:

- It uses only its own generated data and S0 validation. It never reads S1, S5 or any official set.
- It changes nothing in the architecture, the calibration, the loss or the running training.
- Its results must not be used to choose checkpoints for the official experiment.
- It covers one training seed per arm. It can suggest explanations, not establish them.

## Hypotheses and what each one predicts

Written on 2026-12-14, before any run of this diagnostic.

| | Hypothesis | Prediction | Evidence against it |
|---|---|---|---|
| H-P1 | Calibration taught the model to distrust the initial location | Unmoved items are answered clearly better in uncalibrated S0 trajectories; wrong answers avoid the initial location even when the state is simple | Same accuracy in uncalibrated trajectories |
| H-P2 | Unrelated events wear down the stored state | Accuracy falls as events accumulate, even for `OBSERVE` and independent events, and follows the drift of the queried slot | Slot drifts but accuracy holds, or accuracy falls without drift |
| H-P3 | The initial state is badly built or badly recovered | Accuracy is already low with few or no events, and depends on depth or on the position of the initial fact | High accuracy with few events |
| H-P4 | The model follows recent agent moves | In P2 and P3, wrong answers name the last `MOVE` destination much more often than one third of the time | Errors spread evenly over the wrong locations |

The hypotheses can be true together.

## Design

Each base case has an initial state, identifiers, an order of initial facts and one location query. These are identical in all conditions. Only the later events change, and none of them changes the effective location of the queried item `x`. Each condition has one sequence of 16 events, evaluated after 0, 2, 4, 8, 12 and 16 of them, so shorter sequences are prefixes of longer ones.

| Condition | Events |
|---|---|
| P0 | None. This is the zero-event point shared by all the others |
| P1 | `OBSERVE` only |
| P2 | `MOVE` by an agent that carries nothing and is unrelated to `x` |
| P3 | The same agent repeats `TAKE`, `MOVE`, `DROP` with items unrelated to `x` |
| P4 | Failed attempts whose item is `x`, each breaking exactly one precondition |
| P5 | Successful `TAKE`, `DROP`, `GIVE`, `INSERT` or `REMOVE` of `x`. Its direct parent changes, its location does not |

Base cases come from the S0 initial-state generator, with 1,000 cases at each initial depth (1, 2 and 3). They are kept only if every condition is possible: one agent is unrelated to `x`, has empty hands and shares its place with an unrelated loose item, and some agent is where `x` is.

**Relation of each event to `x`:** *direct* if `x` is an argument; *related* if an argument is something that holds, contains or is contained in `x`; *same place* if the only link is the location of `x`; *independent* otherwise. P1 draws these four classes evenly.

**Measures:** accuracy, probability of the correct answer, how often the answer is the last `MOVE` destination when that is wrong, cosine between the slot of `x` and its value right after the initial facts, relative size of each update of that slot, and the distribution of its write gates.

**Second data set:** 4,000 uncalibrated S0 trajectories, to test H-P1.

## Limits known in advance

- Training always has 8 to 16 mixed actions. Zero to four events, and sequences of a single kind, are outside the training distribution. A low score there may come from the unusual format and not from the hypothesis.
- In P5 the depth of `x` changes along the sequence.
- A cosine near 1 does not prove that the information is intact, nor a low one that it is lost.

## Results: POTATO-A, seed 100

Checkpoints at 13,000, 25,000 and 50,000 steps (the end of training). Intervals are 95% over cases and do not cover variation between training seeds. Files: `results/D000/exploratory/`. POTATO-B will be added when its run ends.

### S0 with and without calibrated queries

| Location accuracy | 13k | 25k | 50k |
|---|---:|---:|---:|
| S0 validation, all | 75.7% | 88.8% | 93.2% |
| S0 validation, unmoved items | 55.1% | 80.0% | 89.6% |
| Uncalibrated S0, all | 49.3% | 74.8% | 85.2% |
| Uncalibrated S0, unmoved items | 45.0% | 74.0% | 86.0% |

In uncalibrated S0, the rule that follows `MOVE` and ignores every other action scores 91.2%, above the trained model. The initial location is the answer in 76.3% of those cases, and the model gives it in 66.6%. Where the model assigns it less than 20% probability at 50k (2.8% on average), it is right 21.2% of the time.

### Paired trajectories at 50,000 steps

Location accuracy over 3,000 cases. The half-width of each interval is at most 1.7 points.

| Events | 0 | 2 | 4 | 8 | 12 | 16 |
|---|---:|---:|---:|---:|---:|---:|
| P1, `OBSERVE` | 69.1% | 82.2% | 85.1% | 84.1% | 78.8% | 72.3% |
| P2, independent `MOVE` | 69.1% | 63.3% | 68.5% | 66.0% | 65.7% | 65.1% |
| P3, independent transport | 69.1% | 67.3% | 86.4% | 67.9% | 83.6% | 72.7% |
| P4, failed attempts on the item | 69.1% | 86.0% | 87.0% | 86.1% | 83.4% | 81.4% |
| P5, change of direct parent | 69.1% | 91.3% | 97.7% | 99.7% | 99.9% | 99.6% |

| Queried slot, per event | Relative update | Mean gate |
|---|---:|---:|
| `OBSERVE`, item mentioned | 0.137 | 0.101 |
| `OBSERVE`, related / same place / independent | 0.052 / 0.043 / 0.047 | 0.033 / 0.028 / 0.031 |
| P2, same place / independent | 0.108 / 0.114 | 0.390 / 0.395 |
| P3, same place / independent | 0.270 / 0.211 | 0.557 / 0.312 |
| P4 / P5, item mentioned | 0.284 / 0.293 | 0.392 / 0.414 |

### Reading by hypothesis

- **H-P1, calibration: supported, but not as predicted.** The prediction was better accuracy without calibration. The opposite happened at every checkpoint. The reading that calibration created a reverse shortcut ("doubt the initial location") was made after seeing this. In the training data, when the initial location and the follow-`MOVE` rule agree, they are right 26% of the time; without calibration, 94%. The gap shrinks with training (26, 14 and 8 points) and has not closed. A direct test would need a model trained on uncalibrated or differently calibrated data.
- **H-P2, accumulated interference: not supported as an explanation through drift.** The slot drifts most in P4 and P5 (cosine about 0.08 after 16 events), where accuracy is highest. Within a condition, right and wrong answers have almost the same cosine. Accuracy does fall from 4 to 16 `OBSERVE` events (85% to 72%), so some effect of irrelevant events remains, without a known cause.
- **H-P3, initial state: partly supported.** With no events, accuracy is 81.4%, 65.6% and 60.2% at depths 1, 2 and 3. It is 52.4% when the last fact needed is the final one of the ten, against 84.8% when it is the fourth. A few `OBSERVE` events raise accuracy by 13 to 16 points, so part of the low zero-event score comes from the unusual format or from facts that were only just read.
- **H-P4, recent moves: partly supported.** In P2 and P3, wrong answers name the last `MOVE` destination in 42% to 85% of cases, against 33% if errors were spread evenly. At 13k the effect was irregular and even reversed at some lengths.

### Interim correction from POTATO-B

POTATO-B, trained on the same calibrated data, reaches 99.2% on uncalibrated S0 at 25,000 steps (99.8% on S0 validation). Calibration therefore does not prevent learning the general rule. The weakness described under H-P1 belongs to POTATO-A trained on these data, not to the data alone. The full POTATO-B results will be added when its run ends.

### Cautions

- In P5 the acting agent is always where the item is, and in P4 often is. The events themselves can reveal the location, so high accuracy there does not show that the original memory was kept.
- P3 repeats a cycle of three actions, so different lengths stop at different points of the cycle. This probably explains its jumps between columns.
- S0, S1 and S5 share the same calibration. A model could pass them and still be weaker on ordinary trajectories, and the current protocol would not show it.
