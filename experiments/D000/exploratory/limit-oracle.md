# Exploratory: an oracle with the depth limit that training may have taught

**Status: exploratory. Sections 1 to 5 were written on 2026-12-14, before the oracle was run on any set or compared with any model.** The current generator and everything trained on it are called **V1**. V1 is kept as an experimental condition that contains a possible spurious correlation. Its results and criteria are not changed.

## 1. Which part of the correlation comes from the filter

Let `h` be the number of levels of contents inside the moved item `x`. In V1 training no entity is ever deeper than 3, by design.

| Attempt | Deepest result if applied | If it is valid, what was the depth before? | Can a valid one cross from 3 to 4 in training states? | Cause of the zero success rate beyond 3 |
|---|---|---|---|---|
| `INSERT` | depth(c) + 1 + h | 2 + h, held by the agent | **Yes** | **The filter** removes valid cases and keeps failing ones |
| `TAKE` | 2 + h | 1 + h, on the floor | **Yes**, with h = 2 | **The filter** |
| `GIVE` | 2 + h | 2 + h, the same | No | **Structure**: a result of 4 needs h = 2, and such an item cannot already be held within depth 3 |
| `REMOVE` | 2 + h | depth(c) + 1 + h, at least as deep | No | **Structure**: a result of 4 needs an item that is not inside `c` |
| `DROP` | 1 + h | 2 + h | No | Structure |

For `GIVE` and `REMOVE`, the failing attempts with a result beyond 3 fail by a true precondition, and no valid counterpart was removed. `validity.md` listed the four actions together as if they had one cause. That was imprecise: the spurious part is `INSERT` and `TAKE`. The structural part can still support the same shortcut, because a model sees only that all of them fail.

## 2. The alternative oracle

It applies the true rules, and then rejects a valid action if its result would be too deep. Only the moved subtree is checked: `x` and everything inside it. `MOVE` never changes a depth and is never rejected.

| Version | A valid action is rejected when | Use |
|---|---|---|
| **L-create** | some entity of the subtree would end deeper than 3 **and** deeper than it was | **Main**: the limit applies to depth that the action creates |
| **L-result** | some entity of the subtree would end deeper than 3, whatever it was before | Sensitivity: "anything that ends beyond 3 fails" |

**When the state is already deep** (common in S5 initial facts):

- Initial facts are always accepted, at any depth.
- Deep entities stay, move with their carriers and are read correctly.
- L-create accepts every `GIVE`, `REMOVE` and `DROP`, since none makes the subtree deeper. It rejects an `INSERT` or `TAKE` that takes an entity from 4 to 5, not only from 3 to 4.
- L-result also rejects a `GIVE` or `REMOVE` of an item with two or more levels of contents, and a `DROP` with three or more, even when the action would make things shallower.
- A rejection changes the state, so later preconditions are judged on the oracle's own state. One rejection can make later actions fail or succeed differently.

On V1 training data both versions always agree with the true rules, so training cannot tell the three apart. The script checks this.

## 3. Measures

On the 12,000 exploratory trajectories at depths 4 to 6, main location query; container, holder and the shallow control separately.

1. How often the oracles give different answers, and how often their states differ.
2. Accuracy of the model where the answers agree and where they differ.
3. Share of the model's errors that match the alternative oracle's answer exactly.
4. The same for POTATO-A, and for POTATO-C when its training ends.

**Two references for the third measure.** A wrong answer has three possible locations, so about one third of the errors would match by chance. Harder cases may also disagree more often. A **placebo oracle** therefore rejects the same number of valid actions per trajectory, drawn from those that do *not* go too deep. An effect of the limit must exceed the placebo.

## 4. Hypothesis and predictions

If POTATO-B learned the limit, its errors should concentrate where the oracles differ and should name the alternative answer.

| Quantity, main location query | Prediction |
|---|---:|
| L-create and the true oracle differ | 30% of trajectories |
| POTATO-B accuracy where they agree | 92% |
| POTATO-B accuracy where they differ | 75% |
| POTATO-B errors that match L-create, all errors | 40% |
| Same, only where the oracles differ | 70% |
| Same for the placebo, where it differs | 45% |
| POTATO-A accuracy where they agree / differ | 60% / 42% |

## 5. Reading

- **Limit learned and dominant:** where the oracles differ, most errors match L-create, clearly above the placebo, and accuracy where they agree is close to S0.
- **Limit not important:** similar accuracy where they agree and differ, or matches at the level of the placebo.
- **Mixed:** matches above the placebo, but many errors also where the oracles agree.

This is a comparison of answers, not proof of mechanism. `validity.md` tests single actions directly.

## 6. Results for POTATO-A and POTATO-B (2026-12-14)

Step 50,000, seed 100. On 20,000 V1 training trajectories the alternative rules rejected no valid action, so **training cannot tell the limit from the true rules**.

| Main location query, 12,000 trajectories | Prediction | Observed |
|---|---:|---:|
| L-create and the true oracle differ | 30% | 48.8 ± 0.9% |
| POTATO-B accuracy where they agree | 92% | **96.8 ± 0.4%** |
| POTATO-B accuracy where they differ | 75% | **78.1 ± 1.1%** |
| POTATO-B errors that match L-create, all errors | 40% | **80.5 ± 2.0%** |
| Same, only where the oracles differ | 70% | 92.9 ± 1.4% |
| Same for the placebo, where it differs | 45% | 85.5 ± 3.0% |
| POTATO-A accuracy where they agree / differ | 60% / 42% | 73.3% / 35.2% |
| POTATO-A errors that match L-create, all errors | none made | 61.6 ± 1.3% |

| Where the oracles differ | Follows the true rules | Follows L-create | Other |
|---|---:|---:|---:|
| POTATO-B | 78.1% | 20.3% | 1.6% |
| POTATO-A | 35.2% | **57.2%** | 7.6% |

- L-result explains the errors about as well (79.8% for POTATO-B), so the two versions are not separated.
- POTATO-B by depth, agree / differ: 98.3 / 87.4% at 4, 97.0 / 77.7% at 5, 94.7 / 70.9% at 6. Some loss with depth remains where the oracles agree.

### Reading

By the criteria in section 5, this points to a limit that accounts for most of POTATO-B's errors, although POTATO-B follows the true rules in most of the cases that separate them. POTATO-A follows the limit more often than the true rules.

### What weakens it

- **The placebo was a weak reference.** It rejects actions only in trajectories that also have deep ones, and it often gives the same wrong answer as L-create. Its high match (85.5%) is partly that overlap. Where the two name different wrong answers, POTATO-B's errors match the limit in 76.8 ± 10.0% and the placebo in 23.2%, but this is only 69 errors.
- **A deep action can fail for another reason.** If the model cannot compute a deep `INSERT` or `TAKE`, it gives the same answer as a model that learned a limit. The single-action test in `validity.md` is meant to separate these.
- Trajectories where the oracles agree may also be easier.

### POTATO-C (added 2026-12-14, 22:30)

Step 50,000. S0 location 93.3%, like POTATO-A (93.1%). Exploratory depth sets: 54.6%, 52.4% and 54.2% at depths 4, 5 and 6 (mean 53.7%); shallow control 74.6% to 75.4%.

| Main location query | POTATO-A | POTATO-B | POTATO-C |
|---|---:|---:|---:|
| Accuracy where the oracles agree | 73.3% | 96.8% | 72.1% |
| Accuracy where they differ | 35.2% | 78.1% | 33.1% |
| Follows L-create where they differ | 57.2% | 20.3% | 58.2% |
| Errors matching L-create | 61.6% | 80.5% | 60.5% |

### Transformer and Transformer-L (added 2026-12-15)

Step 50,000. Exploratory depth sets, location: Transformer 47.2%, Transformer-L 41.7% (S0: 92.3% and 95.3%).

| Errors on the main location query matching | Transformer | Transformer-L |
|---|---:|---:|
| L-create | 36.4% | 43.0% |
| L-result | 45.2% | 49.3% |
| Placebo | 6.1% | 5.2% |

### GRU and Transformer+GRU (added 2026-12-15)

Step 50,000. Exploratory depth sets, location: GRU 54.7%, Transformer+GRU 39.9%. S0 location: GRU 56.0%, far below the 95% gate, so its depth result says little; its shallow control is 47% to 49%. Transformer+GRU 91.8%.

| Errors on the main location query matching | GRU | Transformer+GRU |
|---|---:|---:|
| L-create | 24.1% | 40.7% |
| Placebo | 3.9% | 2.9% |
