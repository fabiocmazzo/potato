# Exploratory: a narrower oracle, from the single-action test

**Status: exploratory. Sections 1 to 3 were written on 2026-12-14, before this oracle was run.** It follows [validity.md](validity.md), section 7, where POTATO-B rejected valid `INSERT`s of a container with contents, but accepted empty items reaching the same depth and every `TAKE`.

## 1. Oracles

All of them apply the true rules and only reject some valid actions. Initial facts are always accepted, as in [limit-oracle.md](limit-oracle.md).

| Oracle | A valid action is rejected when |
|---|---|
| **L-contents** (main) | it is an `INSERT`, the item has contents, and some of those contents would end deeper than 3 and deeper than before |
| L-insert | it is an `INSERT`, and some entity of the moved subtree would end deeper than 3 and deeper than before, with or without contents |
| L-create | as in `limit-oracle.md`: any action, same condition |
| Placebo | the same number of valid actions as L-contents, chosen among those that do not go too deep |

L-contents rejects a subset of what L-insert rejects, which is a subset of L-create.

## 2. Measures

The same as in `limit-oracle.md`, on the same 12,000 trajectories: how often each oracle differs from the true one, accuracy where it agrees and where it differs, what the model follows where they differ, and the share of errors that match each oracle. Also the share of errors that **only** L-contents explains among the three, and the errors that L-create explains and L-contents does not.

## 3. Predictions, POTATO-B, main location query

| Quantity | Prediction |
|---|---:|
| L-contents differs from the true oracle | 15% of trajectories |
| Accuracy where it agrees | 93% |
| Accuracy where it differs | 55% |
| Follows L-contents where it differs | 40% |
| Errors matching L-contents | 50% |
| Errors matching L-create but not L-contents | 25% |
| Placebo, follows where it differs | 10% |

If the narrow rule is the main cause, errors matching L-contents should be close to those matching L-create (80.5%), with a smaller set of trajectories, and the accuracy where L-contents differs should be far lower than where L-create differs (78.1%).

## 4. Results (run 2026-12-14, 23:25)

A first run stopped with an indexing error in the per-depth summary, after the main comparison. Only that line was changed; the oracles and predictions are as registered. L-contents rejected 1,048, 1,766 and 2,503 `INSERT`s in the sets at depths 4, 5 and 6.

| POTATO-B, main location query | Prediction | Observed |
|---|---:|---:|
| L-contents differs from the true oracle | 15% | 14.1% |
| Accuracy where it agrees | 93% | 94.7% |
| Accuracy where it differs | 55% | **45.2%** |
| Follows L-contents where it differs | 40% | **53.0%** |
| Errors matching L-contents | 50% | **60.8%** |
| Errors matching L-create but not L-contents | 25% | 22.6% |
| Placebo, follows where it differs | 10% | 30.9% |

| Errors matching each oracle | POTATO-B | POTATO-A | POTATO-C | Transformer |
|---|---:|---:|---:|---:|
| L-contents | **60.8%** | 9.0% | 9.5% | 5.5% |
| L-insert | 71.5% | 10.1% | 10.5% | 6.1% |
| L-create | 80.5% | 61.6% | 60.5% | 36.4% |
| None of the three | 16.4% | 38.2% | 39.1% | 63.1% |
| Location accuracy, depths 4 to 6 | 87.7% | 54.7% | 53.1% | 47.0% |

### Reading

- **For POTATO-B, the narrow rule accounts for about 61% of the errors** at depths 4 to 6. The broader L-create adds about 20 points, and about 16% of the errors match none of the oracles.
- **POTATO-A and POTATO-C fail differently.** Their errors rarely match L-contents (9%) but often match L-create (61%). Where L-create differs, they follow it in 57% to 58% of cases. They seem to apply a broader limit, which `validity.md` did not test on them.
- The Transformer's errors mostly match none of the oracles.
- **The placebo is again a weak reference.** It acts only in trajectories that also contain a deep `INSERT` with contents. Its 30.9% therefore cannot be read as chance.
- One seed per arm and V1 data. These results describe the errors; they do not show why each model chose its rule.

### Other generic baselines (added 2026-12-15)

`narrow-oracle-generic-s100-050000.json`, same oracles and sets.

| Errors matching | Transformer-L | GRU | Transformer+GRU |
|---|---:|---:|---:|
| L-contents | 5.8% | 5.4% | 4.3% |
| L-create | 43.0% | 24.1% | 40.7% |
| None of the three | 56.7% | 75.5% | 59.0% |
| Location accuracy, depths 4 to 6 | 41.6% | 54.9% | 39.4% |

Only POTATO-B's errors follow the narrow rule. The generic baselines follow the broad limit less than POTATO-A and POTATO-C, and most of their errors match no oracle.
