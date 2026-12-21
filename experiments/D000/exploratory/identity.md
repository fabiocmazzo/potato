# Exploratory: do the random identity vectors cause errors at depth?

**Status: exploratory. Written on 2026-12-14, before any run.** Frozen POTATO-B, seed 100, step 50,000, on the exploratory depth sets. Official sets and weights are untouched.

## Question

Every episode draws a new Gaussian unit vector `u_i` in R^64 for each entity. Two entities can be similar by chance. Are errors at depths 4 to 6 caused by the draw (interference between identities) or by the trajectory itself?

## Design

1. One base draw classifies all 4,000 trajectories per depth as right or wrong.
2. From each depth, 150 wrong and 150 right trajectories are sampled: 900 in total.
3. Each is evaluated again with 100 new draws of `u_i` from the original distribution. Everything else is fixed: events, relations, order of facts, slot order and queries.
4. The same is done with 100 sets of **mutually orthogonal** identities, from random orthonormal bases. **This changes the input distribution**, so it is a diagnostic, not a fair test of the model.
5. In every draw the model is also asked for the location of each object or container above the item. The *origin* of an error is the wrong item nearest to the location.

## Statistics

- **The trajectory is the unit.** Draws are repeated measures: they give each trajectory a probability of being right, and all intervals are over trajectories.
- **Selection.** Trajectories chosen because they failed once will look better later by chance alone. The base draw is therefore not among the 100, and the comparison uses the right ones too. Totals for the whole set are weighted by the size of each stratum.
- **Similarity** is analysed within trajectories: for those that are sometimes right and sometimes wrong, the maximum cosine in wrong draws minus that in right draws. This removes differences in difficulty. Three sets are used: the item's chain up to its location, the correct location against the other three, and all 14 entities.

## Definitions

Probability of being right over the 100 draws: **persistent error** at most 5%; **resolved** at least 95%; **unstable** in between.

## Predictions

| Quantity | Prediction |
|---|---|
| Mean probability of being right, trajectories first wrong | 45% |
| Persistent errors among them | 20% |
| Trajectories first right that become persistent errors | below 1% |
| Share of the variance of errors that lies between trajectories | 50% |
| Higher similarity in wrong draws | present but small, below 0.02 in cosine |
| Change in accuracy with orthogonal identities | +1 to +3 points |

## Reading

- Mostly unstable errors that follow similarity, and a clear gain with orthogonal identities, would support interference.
- Unstable errors without a link to similarity would point to a fragile computation that any perturbation can tip.
- Mostly persistent errors would point to the trajectory: its structure or events.

## Results (2026-12-14, 22:30)

The base draw was right in 3,765, 3,507 and 3,315 of 4,000 trajectories at depths 4, 5 and 6.

| Quantity | Prediction | Observed |
|---|---:|---:|
| Mean probability of being right, trajectories first wrong | 45% | **18.0 ± 2.6%** |
| Persistent errors among them | 20% | **58.9 ± 4.5%** |
| Unstable / resolved among them | | 38.0% / 3.1% |
| Trajectories first right that become persistent errors | below 1% | 0 of 450 |
| Share of the variance of errors that lies between trajectories | 50% | **75%** |
| Similarity, wrong minus right draws, chain | below 0.02 | 0.001 ± 0.003 (correlation 0.003) |
| Change with orthogonal identities | +1 to +3 points | **+0.2 ± 0.1** |

- Accuracy over the whole set, weighted by stratum: 87.6%; with a majority vote over 100 draws, 89.2%.
- In 91% of the draws in which a trajectory fails, the first wrong item is at the same depth.

### Reading

Interference between identities is not supported: errors do not follow the similarity of the identities, and orthogonal identities change nothing. Most errors belong to the trajectory, not to the draw. The remaining instability (about 17% of trajectories are sometimes right and sometimes wrong) is real but small, and is no greater with similar identities.
