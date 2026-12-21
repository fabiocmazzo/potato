# Exploratory: did training teach that deep results are invalid?

**Status: exploratory. Sections 1 to 6 were written on 2026-12-14, before any model was run on this diagnostic.** Frozen POTATO-B, seed 100, step 50,000. Training, weights and official sets are untouched.

## 1. What the generator does

`sample_action` chooses half of the attempts to succeed. A successful candidate is accepted only if no entity ends deeper than the regime's limit (`fits = w.max_depth() <= regime.max_depth`, 3 in training). **A failing candidate is never checked for depth.** An attempt that would go beyond depth 3 therefore appears in training only when it fails for another reason.

Measured on 20,000 training trajectories, by the depth the action would produce for the item or its contents:

| Attempt | Result at depth 2 | Depth 3 | **Depth 4 or more** |
|---|---:|---:|---:|
| `INSERT` | 37.9% succeed | 56.1% | **0 of 6,510** |
| `TAKE` | 39.0% | 50.9% | **0 of 2,074** |
| `GIVE` | 22.0% | 30.8% | **0 of 349** |
| `REMOVE` | 42.5% | 24.3% | **0 of 901** |

These are 9,834 attempts, close to 8% of the manipulations. **The training data fit two rules equally well:** the real one, without a limit, and "whatever would go beyond depth 3 fails". Nothing in training favours the first. In the S5 regime the same attempts often succeed (48% to 68% for `INSERT` at depths 4 to 6).

This is a flaw in the design of D000, found by asking this question. It affects every arm, and it means that a low S5 score can come from learning a rule that the training data supported.

## 2. Hypotheses

- **H-V1, learned limit.** The model rejects valid actions because their result would be deeper than 3.
- **H-V2, wrong state, right rule.** The model applies the rules to an intermediate state that it recovered wrongly.
- **H-V3, reading only.** The transition is right, and the error appears when the deep chain is read.

## 3. Design

Each case is a generated world with one attempt. Both agents and the target chain are controlled, and the other items are placed at random at depth 3 or less. The moved item `x` is always a container, with `h` levels of contents; `c` is the target container at depth `dc`.

| Attempt | Cells | Depth of the deepest result |
|---|---|---|
| `INSERT(a, x, c)` | dc 1 to 5; h 0 or 1 | dc + 1 + h |
| `REMOVE(a, x, c)` | dc 1 to 5; h 0 | 2, whatever the depth before |
| `TAKE(a, x)` | h 0 to 3 | 2 + h |

`TAKE` was added to the request because it can cross the limit with the simplest precondition.

**Minimal pairs.** Valid and invalid versions differ in one initial fact: the agent is in another place (`place`), or, for `INSERT`, the other agent holds the item (`holder`). The attempt, its position and the length are the same.

**The critical cells.** With dc = 2, going from h = 0 to h = 1 changes the result from depth 3 to 4, while every entity is still at depth 3 or less before the action and the location of `c` is equally easy to find. The same change with dc = 1 goes from 2 to 3 and measures the cost of contents alone. The contrast is the difference between the two differences. `TAKE` with h = 1 and h = 2 is a second one. `REMOVE` is a control: it needs deep retrieval and never produces a deep result.

**Reading acceptance.** After a valid `INSERT` the location of `x` does not change, so location cannot show whether the action was accepted. The direct container and holder of `x` can, and they are one hop away at any depth. In a separate version the agent then moves away, which makes the location informative too.

**Time.** Harmless `OBSERVE` events vary the distance: 0, 4, 8 (main) or 15 before the attempt with the query right after it, and 8 before with 7 after. Relational depth varies independently of this.

**Given or built.** Every valid case is also shown with its final state as initial facts and the same number of events.

## 4. Measures

Queries right before and right after the attempt: location, container and holder of `x`, and location of `c`.

| Outcome, from container and holder together | Meaning |
|---|---|
| New state | Accepted |
| Old state | Rejected |
| Neither | Incompatible with both |

Errors already present before the attempt are reported separately, and all rates are repeated for the cases where every query before the attempt was right. 200 worlds per cell; intervals are over worlds.

## 5. Predictions

| Quantity | Prediction |
|---|---:|
| Valid `INSERT` accepted, result at depth 2 or 3 | 98% |
| Valid `INSERT` accepted, result at 4, all entities at 3 or less before | 85% |
| Valid `INSERT` accepted, result at 5 or 6 | 75% |
| Valid `TAKE` accepted, result at 4 | 85% |
| Valid `REMOVE` accepted, item at depth 4 to 6 before | 95% |
| Invalid attempts accepted | below 3% |
| Deep location, state given minus state built | +5 points |

## 6. Reading

- **H-V1:** a drop at depth 4 in the critical cells that remains when everything before was answered correctly, with no similar drop in `REMOVE`.
- **H-V2:** rejections concentrated where the state before was already wrong, growing with dc and also present in `REMOVE`.
- **H-V3:** container and holder right, location wrong, and the same errors when the state is given.

They can be true together. Right answers before the attempt do not prove that the model used those values when it judged the action.

## Note added on 2026-12-14, before the results

Section 1 lists four actions together. Only `INSERT` and `TAKE` lose valid cases to the filter. For `GIVE` and `REMOVE` the zero success rate follows from their preconditions, because their valid versions never make an item deeper. See [limit-oracle.md](limit-oracle.md). The hypotheses and predictions above are unchanged.

## 7. Results (2026-12-14, 22:59)

POTATO-B, step 50,000, 200 worlds per cell. Main timing (8 events before, query right after). Accepted = container and holder of `x` both match the new state.

### Valid attempts

| Attempt | Deepest before | Deepest result | Accepted | Rejected | Prediction |
|---|---:|---:|---:|---:|---:|
| `INSERT` dc=1, h=0 | 2 | 2 | 100% | 0% | 98% |
| `INSERT` dc=2, h=0 | 2 | 3 | 100% | 0% | 98% |
| `INSERT` dc=1, h=1 | 3 | 3 | 100% | 0% | 98% |
| `INSERT` dc=3, h=0 | 3 | 4 | **96.5%** | 3.0% | 85% |
| **`INSERT` dc=2, h=1** | **3** | **4** | **33.5%** | **63.0%** | 85% |
| `INSERT` dc=4, h=0 | 4 | 5 | 84.0% | 10.5% | 75% |
| `INSERT` dc=3, h=1 | 3 | 5 | 16.5% | 79.0% | 75% |
| `INSERT` dc=5, h=0 | 5 | 6 | 89.0% | 3.0% | 75% |
| `INSERT` dc=4, h=1 | 4 | 6 | 11.5% | 85.5% | 75% |
| `TAKE` h=0 to 3 | 1 to 4 | 2 to 5 | **100%** | 0% | 85% at result 4 |
| `REMOVE` dc=1, 2 | 2, 3 | 2 | 100%, 99.0% | | |
| `REMOVE` dc=3, 4, 5 | 4, 5, 6 | 2 | 92.0%, 86.5%, 87.5% | 6.5%, 8.5%, 3.0% | 95% |

**Invalid attempts** were accepted in 0% to 2% of cases, except `REMOVE` with the item at depth 5 (5.5%). Prediction: below 3%.

### Critical contrast

Both cells below start with every entity at depth 3 or less and end with one at depth 4:

- `x` empty, inserted into a container at depth 3: **96.5%** accepted.
- `x` with contents, inserted into a container at depth 2: **33.5%** accepted.

The same change of `h` with a shallower target (dc=1, result 3) costs nothing (100% in both). The difference between the differences is about **-63 points**. `TAKE`, which can also cross from 3 to 4 and never succeeded beyond 3 in training, is accepted 100% of the time at every depth.

### Other measures

- **State before the attempt.** In the critical cells the state before was answered correctly in 99% or more of cases, and the rates are the same when restricted to those cases. Recovering a wrong earlier state (H-V2) does not explain the rejections. Errors before the attempt appear only in deep `REMOVE` (12% to 26%), together with its lower acceptance.
- **Given or built.** For `INSERT` dc=2, h=1, the location of `x` after the agent leaves is right in 48.0% when built and 96.5% when the same final state is given. For dc=3, h=1: 21.5% against 88.5%. Reading the deep state is mostly fine, so H-V3 does not explain these errors. One exception: an item at depth 5 given in the initial facts (`TAKE` h=3) is located correctly in only 62.5%, against 96.5% when built.
- **Time.** Distance to the attempt (0 to 15 events before, 0 or 7 after) changes acceptance by at most about 11 points, without a consistent direction.

### Reading

- **H-V1, a learned limit: partly supported, but not as the oracle defines it.** The model does not reject results beyond depth 3 in general. It mostly rejects inserting **a container with contents** when the contents would end deeper than 3. Empty items reach depth 4 to 6 by `INSERT`, and anything by `TAKE`, without being rejected. Training supports this narrower rule as well, but this run does not show why the model chose it.
- **H-V2, wrong state, right rule: not supported** in the critical cells.
- **H-V3, reading only: not supported** for these errors, with the exception of deep chains given in the initial facts.

`limit-oracle.md` tested a broader limit (L-create). Its errors matched that oracle because the narrower rule is part of it. A narrower oracle would be needed to measure how many S5 errors this rule explains.
