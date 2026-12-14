# D000 protocol

**Status: draft, not frozen.** It becomes binding once the pilot values marked *(pilot)* are filled in and the file is committed as frozen, before any official run.

**Decisions closed on 2026-12-14**, before any model was evaluated at depths 4 to 6. The only results known then were on S0, from one pilot run each: POTATO-A ended at 93.1% and POTATO-B had passed 99% at step 35,000 of 50,000.

| Decision | Choice |
|---|---|
| Primary comparison | POTATO-B against the best generic baseline **and** against POTATO-C, which now always runs |
| Training length | 50,000 steps for every arm |
| Seeds | 10, fixed |
| Added secondary set | S0 without calibrated queries |

An [exploratory look](exploratory/depth.md) at depths 4 to 6 follows this decision. It uses a separate data set and the pilot seed, and it does not count as evidence for the hypotheses below.

## 1. Question and hypotheses

Does an architecture in which each entity gathers its own information during updates (**POTATO-B**) generalize to unseen relational depth better than generic sequence models (**Transformer**, **Transformer-L**, **GRU**, **Transformer+GRU**), and does the gain come from binding workspaces to entities rather than from the extra compute (**POTATO-C**)? See [research_question.md](../../docs/research_question.md) and [architecture.md](../../docs/architecture.md).

- **Primary, both parts required:** in world W1, POTATO-B has higher effective-location accuracy at 4 to 6 hops (S5), by at least 5 percentage points, than (a) the best generic baseline and (b) POTATO-C.
- **Secondary:** POTATO-B against **POTATO-A**, the shared-workspace arm, which uses about 5.4 times less arithmetic. POTATO-A1, POTATO-B1 and POTATO-A-U1 ask whether multi-round reads matter during updates or at the query.
- **Null position:** without (a), the slot architecture is not worthwhile here. With (a) but not (b), the gain is explained by compute, not by binding.

## 2. World

**Entities (14, fixed):** 2 agents, 2 objects, 6 containers, 4 locations.

**Direct relations:** each agent is `AT` a location. Each object or container has exactly one parent: `AT` a location, `HELD_BY` an agent or `INSIDE` a container. `ON` is left out because it would behave like `INSIDE`.

**Derived relation:** the effective location is the location reached by following parents. **Depth** is the number of hops: an object on the floor has 1, one held by an agent has 2, and one in a held box has 3.

| Action | Succeeds if | Effect |
|---|---|---|
| `MOVE(a, l)` | `a` is not already at `l` | `AT(a, l)` |
| `TAKE(a, x)` | `x` is directly `AT` the location of `a` | `HELD_BY(x, a)` |
| `GIVE(a, b, x)` | `a` holds `x`, `a ≠ b`, same location | `HELD_BY(x, b)` |
| `DROP(a, x)` | `a` holds `x` | `AT(x, location of a)` |
| `INSERT(a, x, c)` | `a` holds `x`; `c` is at the same effective location; `c` is neither `x` nor inside `x` | `INSIDE(x, c)` |
| `REMOVE(a, x, c)` | `x` is directly in `c`; `c` is at the same effective location as `a` | `HELD_BY(x, a)` |
| `OBSERVE(a, x)` | always | none |

**Invariants:** one parent per item, no cycles, every chain ends in a location.

- **W1 (main):** attempts may fail. A failed attempt changes nothing and is not flagged to the model. Each attempt is drawn to succeed or fail with equal chance, and failures break exactly one precondition. `MOVE` and `OBSERVE` are not balanced: a `MOVE` to the current place leaves the same state whether or not it counts as a failure. Choosing the queries (section 3) favours trajectories with more failures, so the rates in the final data are lower; they are listed in `results/D000/gates.json`.
- **W0 (control):** every action succeeds.

**Queries:** effective location (primary), direct container and direct holder (the last two may be `NONE`). One query of each type per trajectory, always about an object or container, each answered independently and never shown before the end. S5 trajectories also carry the shallow control query. Containment and same-location queries are deferred.

## 3. Data regimes

| Regime | Actions | Depth | Use |
|---|---|---|---|
| Training, validation, S0 | 8 to 16 | 1 to 3 | In-distribution |
| **S5, depth** | 8 to 16 | 4, 5, 6 | **Primary** |
| S5-shallow | the S5 trajectories | 1 to 3 | Separates depth from distribution shift |
| S1, length | 30, 100, 300 | 1 to 3 | Secondary |
| S6, pairs | built on S0 and S5 | as source | Secondary |

In training, no entity ever exceeds depth 3: attempts that would succeed and exceed it are resampled. Deep test states come partly from the initial state, so S5 needs no extra length.

**Choice of queries.** In raw trajectories most items never change place, so following `MOVE` and ignoring every other action answered 92% of S0 location queries. The main query is therefore chosen by rejection sampling. For each depth and length, weights are fitted so that each shortcut is right about as often as a random guess (25%), and each partial tracker at most about half of the time. Depth and length are drawn first and kept, so the rejection does not change their distribution. The shallow control query in S5 is not calibrated: the same shortcut still answers 54% to 57% of those queries.

S6 pairs differ in one event. In half of them the correct answer changes, and in half it does not. A pair counts only if both answers are right.

S2 (entity count), S3, S4 (composition), S7 and S8 are left out to keep one main question. S1 mixes length with distractors, so it supports no claim about persistence alone.

Training data is a fixed set of 2 million trajectories *(pilot)*, generated once and shared by all arms, because rejection makes generation slow (about 30 ms per S0 trajectory on one core). Entity slots, fact order and identifier vectors are drawn again at every use. Training, validation, test and pilot use separately named random streams. Test sets are generated once, hashed, and shared by all arms: 4,000 trajectories per S5 depth and per S1 length, and 4,000 for S0.

## 4. Dataset gates (before any training)

1. The simulator agrees with an independent second implementation on 100,000 random trajectories, and the invariants hold.
2. Every shortcut is scored on every regime. On effective location, none may exceed chance (25%) by more than 10 points. A shortcut is a rule that ignores changes to who holds or contains what.
3. Partial trackers, which follow such changes incompletely, stay below 70% in every W1 regime. They include the solver that assumes every attempt succeeds. Otherwise, failures matter too little and the generator is revised.
4. Permuting entities and slots leaves the ground truth unchanged up to the same permutation.

### Results of the gates (2026-12-13)

Run `uv run python -m potato.gates results/D000/gates.json` to reproduce. The table covers the main location query.

| Regime | Best single shortcut | All shortcuts combined | Best partial tracker | Everything combined |
|---|---:|---:|---:|---:|
| S0 | 26.6% | 40.0% | 51.4% | 58.0% |
| S1, 30 / 100 / 300 actions | 28.4 / 29.2 / 28.7% | 37.0 / 32.9 / 29.4% | 51.3 / 51.1 / 52.1% | 58.1 / 53.0 / 53.6% |
| S5, depth 4 / 5 / 6 | 27.9 / 28.8 / 28.4% | 43.1 / 47.1 / 49.7% | 51.2 / 50.8 / 51.4% | 59.7 / 61.2 / 62.2% |
| W0 | 26.9% | 38.3% | not applicable | not applicable |

- **All four gates pass.** The two implementations agreed on 100,000 trajectories, and renaming entities never changed an answer.
- **This was not the first version.** The raw generator was never put through the gates, because the 92% shortcut was already visible. The first full run failed gate 2, with 36.5% in S0, 39.5% in S1-30 and 36.2% in S5-4. The generator was then corrected, not the limit: it had favoured trajectories with many acceptable queries.
- **The floor is not 25%.** A model could combine shortcuts and reach 40% in S0 and 43% to 50% in S5 without following a single manipulation. Results must be read against the "combined" columns. No gate covers this, because it was measured only after the gates were written.
- **Both implementations were written by the same author**, so a shared misreading of the rules would not be caught.

## 5. Training

- AdamW, batch of 256 trajectories, 50,000 steps, cosine schedule, gradient clipping, BF16 where stable.
- Loss: final-answer cross-entropy only. No intermediate states, success flags or auxiliary losses.
- Tuning: 8 configurations per arm (learning rate, weight decay, dropout), one seed each, at 10,000 steps, chosen on S0 validation loss only.
- Same data order for all arms within a seed. The last checkpoint is evaluated, with no early stopping.
- Because arms differ in compute, learning curves are reported against both examples and FLOPs.

## 6. Pilot

The pilot trains POTATO-A and POTATO-B with one seed each (seed 100), which is never reused. It must answer:

1. **Is the task learnable?** At least one of them reaches 95% on S0 effective location. If neither does within twice the budget, D000 stops: the finding is that answer-only supervision failed here, and a redesign gets a new identifier.
2. **What does it cost?** Measured time and memory replace the estimates in section 9.

The earlier plan of five pilot seeds served to choose the number of official seeds from the spread of the S5 difference. That number is now fixed at 10. If the spread is large, the intervals will be wide and the outcome inconclusive; seeds are not added after seeing the results.

## 7. Metrics and analysis

**Primary metric:** effective-location accuracy in S5, as the unweighted mean over depths 4, 5 and 6.

**Primary analysis:** per training seed, the difference POTATO-B minus the best generic baseline (the one with the highest mean S5 accuracy) and the difference POTATO-B minus POTATO-C; mean with a 95% t interval over 10 seeds, and an exact sign-flip test. Both must pass, so no correction is needed between them. A bootstrap over both seeds and test trajectories is a sensitivity check. Seed variation and test-sampling variation are reported separately.

**Secondary comparisons (Holm-corrected):** POTATO-B against POTATO-A and POTATO-B1 on S5; POTATO-A against POTATO-A1, POTATO-A-U1 and the best generic baseline on S5; POTATO-B against the best generic baseline, POTATO-C and POTATO-A on S1, S6 pairs and uncalibrated S0.

**Uncalibrated S0:** 4,000 S0 trajectories whose main query is not chosen by rejection, from their own stream. All other sets share the calibration, so a model could pass them and still be weak on ordinary trajectories. Results are read against the follow-`MOVE` rule, which scores about 91% there.

**Also reported:** cross-entropy, accuracy by query type, depth and length, drop from S0, invariance to entity permutation and irrelevant events, every seed individually, and accuracy against training and inference FLOPs. Parameters, peak memory, state size, time and latency are reported for each arm.

Seeds that diverge or fail to learn stay in the analysis. A rerun is allowed only for hardware or software faults, and is logged.

## 8. Decision rules

**Validity:** the dataset gates passed, and POTATO-B averages at least 95% on S0. If a compared arm does not reach 95% on S0, that comparison is reported as a learnability difference and its depth result is inconclusive.

| Outcome | Rule |
|---|---|
| **POTATO-B supported** | POTATO-B beats both the best generic baseline and POTATO-C by at least 5 points on S5, both intervals above 0 |
| **Compute, not binding** | POTATO-B beats the best generic baseline as above, and the interval of POTATO-B minus POTATO-C ends below 5 points |
| **Rejected** | The interval of POTATO-B minus the best generic baseline ends below 5 points |
| **Inconclusive** | Anything else, or a validity failure |

Whether POTATO-A is the better choice for its cost is reported separately: if POTATO-B does not beat it by 5 points, the cheaper arm goes on to later experiments.

**W0 control:** POTATO-B, POTATO-C and the best generic baseline are also trained on W0 to verify whether the advantage narrows when preconditions never fail.

**Diagnostics (exploratory):** separately trained linear probes for direct parent and effective location, measured right after a `MOVE` and before any query, show whether carried entities are updated eagerly. Swapping slots between paired trajectories tests whether the decoded information is actually used. Probe accuracy alone is not treated as causal evidence.

## 9. Scale

### Measured on the local RTX 4060 Laptop (2026-12-13)

Batches of 256, S0 lengths, BF16, repeated parts compiled. Each figure comes from 12 training steps, so long runs may be slower. Source: `results/D000/bench_rtx4060.json`.

| Arm | Hours for 50,000 steps | Peak training memory |
|---|---:|---:|
| GRU | 0.2 | 0.2 GB |
| Transformer, Transformer+GRU | 0.3 | 0.3 GB |
| Transformer-L | 1.4 | 1.1 GB |
| POTATO-A1 / POTATO-A | 2.0 / 2.6 | 0.6 GB |
| POTATO-B1 / POTATO-B | 4.6 / 5.0 | 3.2 / 3.3 GB |
| POTATO-C | 4.8 | 3.0 GB |

- Pilot as first planned, 5 seeds of POTATO-A and POTATO-B: about 38 hours. It was reduced to one seed each.
- The pilot run of POTATO-A took 1.15 hours, less than half of the benchmark figure, so the totals here are probably too high.
- Official runs, 10 seeds, all arms, plus W0: about 290 hours, without tuning.
- Training set of 2 million trajectories: 3 to 4.5 hours on 16 threads, once.
- POTATO-B does 5.4 times the arithmetic of POTATO-A but takes only about twice the time. Both measures must be reported.
- The FLOP counter does not see inside the built-in GRU layer, so its counts for GRU and Transformer+GRU are too low. The analytic figures apply to those two.

### Earlier estimates, kept for comparison

From the analytic figures, counting training as three forward passes:

| Item | Estimate |
|---|---|
| One POTATO-B run (50,000 steps of 256) | about 44 PFLOP |
| Same on an RTX 4060 at an assumed 2 to 5 TFLOP/s sustained | about 2.5 to 6 hours |
| Official runs, 10 seeds, all arms, plus W0 | about 2.2 EFLOP, or 120 to 310 hours on the RTX 4060 |
| Tuning (8 short runs per arm) | not included; about 16% of the cost of the official runs |

The sustained speed is a guess. Small recurrent steps often use a GPU poorly, so the real time may be longer. The full set probably needs a rented RTX 4090. The simulator, the dataset gates and the pilot fit on the local machine.

If the budget must shrink, drop arms in this order: Transformer-L, Transformer+GRU, POTATO-A1 and POTATO-B1. Keep POTATO-A, POTATO-B, POTATO-C, GRU and Transformer.

## 10. Records

Each run stores its configuration, seeds, git revision, test-set hash, per-example predictions and resource use in JSON or JSONL, and supports checkpoint and resume. Runs started after 2026-12-14 also log the training loss by query type and keep the weights every 5,000 steps (`--keep-every`, `--keep-at`). Kept weights are for analysis only: the last checkpoint is the one evaluated. Required automated tests: transitions, invariants, permutation, leakage heuristics, split separation, reproducibility, and equality of the information given to each model.

## 11. Recommendation

**Implement it in stages, and commit to the full run only after the pilot.** The simulator, the gates and the pilot are cheap, and they can stop the project early for good reasons. Do not rent GPUs yet.

**The strongest argument against the experiment:** the world has a short, generic solution. Remember each entity's direct parent and follow parents when needed. POTATO-A can express it with the same parameters and about one sixth of the compute. If training finds it, POTATO-B has nothing to add. If training does not find it, the likely obstacle is learning from final answers alone, which would affect POTATO-B too.

**Expectation, recorded in advance:** for the original primary hypothesis (POTATO-B above POTATO-A), roughly a 20% chance of support. For the one adopted on 2026-12-14, after the S0 pilot and before any deep result, roughly 40%. These are judgements, not calculations.

**Why do it anyway:** the POTATO-A/POTATO-B pair differs in a single factor, so a rejection is also informative. It would stop the project before the costlier D002 to D004.
