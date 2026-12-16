# Exploratory: audit of the generator and its calibration, V1 against V2

**Status: exploratory, 2026-12-15.** Requested after a review of `generate.py`, `world.py` and `calibrate.py`, before any further training. The generator was not changed, no model was trained, and no data was rewritten. Code: `v2_audit.py` (CPU), summary: `v2_audit_report.py`. Results: `results/D000/exploratory/v2-audit/`.

Scope: the S0 regime, which is the training data, and all 27 of its cells (depth 1 to 3, length 8 to 16).

## Method

- **Stages 1 and 2:** 20,000 runs per version. V1 and V2 use the same seeds, so each run starts from the same `initial_state()`.
- **Stages 3 and 4:** 3,000 runs per cell and version through `cut()`. Each candidate is weighted three ways:
  - all equal (`cut()`);
  - as `fit()` assumes, with acceptance probability p = min(1, exp(logw − top)) for every candidate;
  - as `episode()` actually samples: the exact probability that the candidate is the first one accepted in its run, p_i × ∏_{j<i}(1 − p_j). When no candidate is accepted, a new run is drawn.
- **Built data:** 40,000 episodes sampled from each 2-million-episode training file.
- **Point 2:** every candidate of every moving action in every state of 1,000 runs per version is classified. Realized attempts are counted over 4,000 runs.

## Point 1: calibration against effective sampling

`fit()` counts every candidate yielded by `cut()`. `episode()` keeps only the first candidate accepted in a run. On average 10% of the runs that produce an episode had two or more acceptable candidates (V1 10.3%, V2 9.8%; up to 22% in one cell). Those extra candidates are lost.

| Mean over the 27 cells | V1 | V2 |
|---|---:|---:|
| Total variation between the predicted and the effective distribution of hit patterns | 0.033 (max 0.057) | 0.030 (max 0.053) |

| Rule, hit rate | Target | V1 predicted | V1 effective | V1 built | V2 predicted | V2 effective | V2 built |
|---|---:|---:|---:|---:|---:|---:|---:|
| initial_location | 25 | 25.1 | 26.5 | 26.0 | 25.1 | 26.4 | 26.1 |
| last_move | 25 | 24.9 | 25.6 | 25.6 | 25.5 | 26.1 | 25.5 |
| last_mention | 25 | 24.9 | 25.5 | 25.4 | 25.1 | 25.6 | 25.5 |
| most_mentioned | 25 | 24.7 | 25.2 | 25.5 | 24.9 | 25.5 | 25.4 |
| last_actor | 25 | 24.8 | 25.5 | 25.3 | 25.4 | 26.0 | 25.4 |
| assume_failure | 25 | 25.0 | 26.6 | 26.3 | 25.3 | 26.8 | 26.4 |
| last_toucher | ≤ 50 | 37.6 | 38.9 | 39.3 | 37.7 | 38.8 | 38.2 |
| touch_place | ≤ 50 | 44.8 | 45.7 | 46.2 | 44.7 | 45.5 | 44.9 |
| assume_success | ≤ 50 | 49.1 | 50.3 | 50.7 | 50.2 | 51.3 | 51.0 |

- **The gap is systematic.** Every shortcut is more often right in the effective distribution than predicted: +0.5 to +1.6 points over all cells, and up to 3.7 points in one cell. The built data agree with the effective distribution, not with the prediction. This confirms that the calculation describes what `episode()` does.
- **The effect is small and the same in V1 and V2.** It does not explain any difference between the two versions.
- The partial trackers stay at or below 50%, except `assume_success` at 50.7% and 51.0%, just above its bound.

## Point 2: what the V2 rule removes

Candidates eligible for sampling (valid, or with exactly one broken precondition), in the states of V1 runs. Precondition numbers follow `World.conditions`.

| Action / condition | Eligible | Removed by the V2 rule | Removed by the V1 rule |
|---|---:|---:|---:|
| `TAKE` valid | 78,070 | 9,851 (12.6%) | 9,851 |
| `TAKE` not at the agent's place (1) | 206,210 | **25,253 (12.2%)** | 0 |
| `GIVE` giver does not hold it (0) | 180,062 | **8,610 (4.8%)** | 0 |
| `GIVE` agents apart (1) | 83,411 | 0 | 0 |
| `INSERT` valid | 243,872 | 76,042 (31.2%) | 76,042 |
| `INSERT` not held (0) | 1,452,800 | **431,709 (29.7%)** | 0 |
| `INSERT` container elsewhere (1) | 300,336 | **64,609 (21.5%)** | 0 |
| `INSERT` cycle (2) | 35,221 | 0 | 0 |
| `REMOVE` not in that container (0) | 1,670,939 | **60,376 (3.6%)** | 0 |
| `REMOVE` container elsewhere (1) | 200,168 | 0 | 0 |
| `DROP`, all | 832,816 | 0 | 0 |

**Removed cells for `GIVE`, `REMOVE` and `TAKE`.** All of them are items **at depth 1 with a subtree of height 2**, and the rule removes 100% of each cell:

- `GIVE` (0), height 2, depth 1;
- `REMOVE` (0), height 2, depth 1;
- `TAKE` (1), height 2, depth 1;
- `TAKE` valid, height 2, depth 1, which V1 removed as well.

Forcing any of these moves puts the item at depth 2 and its contents at depth 4. A valid `GIVE` or `REMOVE` cannot do this: the item is already at depth 2 or more.

**Realized attempts on items with a subtree of height 2** (4,000 runs):

| Action | V1 | V2 |
|---|---:|---:|
| `TAKE` fails | 2,050 | **0** |
| `INSERT` fails | 921 | **0** |
| `REMOVE` fails | 849 | **0** |
| `GIVE` fails | 312 | **0** |
| `DROP` fails | 1,474 | 1,980 |
| Any action succeeds | **0** | **0** |

- **In S0, a subtree of height 2 is never moved successfully, in either version.** With a limit of 3 no valid action can move it: it can be neither held nor taken, and it cannot sit inside a container.
- **V1 shows such subtrees in failing attempts. V2 removes all of them except `DROP`,** which always fails for these items because they cannot be held.
- V2 therefore gives **less** evidence about how deep subtrees behave, not more: neither the positive nor the negative case appears.
- S5 trajectories (limit 6) can contain these moves; how often they matter for the depth queries was not measured.

Failing attempts on items with contents (height 1 or more), per run: V1 6.79, V2 5.91. By action:

| Action | V1 | V2 | Change |
|---|---:|---:|---:|
| `INSERT` | 1.49 | 0.98 | −34% |
| `TAKE` | 1.68 | 1.26 | −25% |
| `REMOVE` | 1.24 | 1.13 | −9% |
| `GIVE` | 0.92 | 0.89 | −4% |
| `DROP` | 1.47 | 1.66 | +13% |

## Point 3: where the structures diverge

| Metric | initial_state V1 / V2 | run states V1 / V2 | cut V1 / V2 | episode, effective V1 / V2 | built data V1 / V2 |
|---|---:|---:|---:|---:|---:|
| Some item at depth 3 | 0.847 / 0.847 | 0.738 / 0.737 | 0.771 / 0.769 | 0.764 / 0.768 | 0.766 / 0.766 |
| Containers inside containers | 2.505 / 2.505 | 2.304 / 2.303 | 2.366 / 2.353 | 2.368 / 2.366 | 2.365 / 2.371 |
| Some subtree of height 2 | 0.296 / 0.296 | 0.333 / 0.331 | 0.338 / 0.335 | 0.271 / 0.274 | 0.270 / 0.270 |
| An agent carries a subtree | 0.634 / 0.634 | 0.485 / 0.485 | 0.515 / 0.515 | 0.571 / 0.574 | 0.574 / 0.574 |
| Failing attempts, item with contents, per trajectory | | 6.79 / 5.91 per run | 1.60 / 1.39 | 1.56 / 1.39 | 1.57 / 1.40 |
| Failing attempts, subtree of height 2 | | 1.42 / 0.50 per run | 0.34 / 0.12 | 0.27 / 0.10 | 0.27 / 0.10 |
| Successful attempts, item with contents | | 3.05 / 3.05 per run | 0.73 / 0.73 | 0.96 / 0.95 | 0.97 / 0.97 |

The initial-state columns are the states that open each run. The other columns describe the states at the start of each window or episode.

- **`initial_state()`: identical**, as expected. The code does not depend on the version, and the seeds are the same.
- **`run()`: the divergence starts here, and only in the failing attempts.**
  - The states reached are almost the same: every state metric differs by under 0.01.
  - Successful attempts are identical.
  - Failing attempts on items with contents fall by 13%, and those on subtrees of height 2 by 64%.
- **`cut()` and `episode()` add no divergence of their own.**
  - The V1/V2 ratios of the failure counts are the same as in `run()`: 0.87 and 0.36.
  - Calibration changes the structure the same way in both versions. It favours episodes where an agent carries a subtree (0.52 → 0.57) and disfavours subtrees of height 2 (0.34 → 0.27).
- **The built data match the effective distribution** to within 0.01 on every metric.

## Point 4: calibration audit

| | V1 | V2 |
|---|---:|---:|
| Candidates whose log-weight exceeds the fitted `top` | 0 | 3 in a million |
| Share of effective / built episodes affected | 0 / 0 | 0.03% / 0.03% |
| Largest final step of the fit (`error`) | 0.001 | 0.001 |
| Cells at the stopping threshold (`error` rounds to 0.001) | 5 of 27 | 6 of 27 |
| Coefficients at ±8 | 0 | 0 |
| Partial-tracker coefficients at their bound 0 (inactive) | 44 of 81 | 44 of 81 |
| Acceptance, mean (minimum) | 1.45% (0.19%) | 1.41% (0.18%) |

**Residuals of the shortcuts in the built data,** about 1,400 to 1,550 episodes per cell:

- **Pooled over cells:** +0.3 to +1.4 points above the 25% target.
- **Per cell:** at most 5.0 points in V1 and 4.4 in V2.
- **Beyond sampling noise:**
  - the mean z-score is +0.6 in V1 and +0.6 in V2;
  - |z| > 2 occurs in 16% of rule-and-cell pairs in V1 and 11% in V2, against the 5% expected from noise.
- **Cause:** the upward bias of point 1. All residuals stay well below gate 2 (35%).

Exceeding `top` is negligible. The fit has converged to its threshold. No coefficient is stuck at ±8.

## Where V1 and V2 start to diverge

**In `run()`, in the failing attempts that touch items with contents, and nowhere else.**

- **Initial states:** identical.
- **States reached and successful attempts:** the same within 1%.
- **After `run()`:** calibration and `cut()` neither amplify nor reduce the difference. The mismatch between `fit()` and `episode()` (point 1) is real but small, and the same in both versions.

**Implications for the V2 result** (exploratory, not tested):

- The V2 rule removes a whole class of negative examples: every attempt to move a subtree of height 2, except `DROP`. In S0 no such move can ever succeed, so in V2 training these structures never move in any attempt.
- **In both versions, no training trajectory contains a successful move of a subtree of height 2.** The depth sets can require it. This is a property of the S0 limit, not of either version, and it may matter more than the asymmetry that V2 corrected.
