# K1-R — proposal for a revised generator

Status: proposal, 2026-12-18. Nothing here is implemented or trained. K1 as it stands (code, data, checkpoints,
results, criteria) is kept unchanged as an **independent exploration**. K1-R would live in its own folder
(`experiments/K1R-acquisition-order/`, `data/K1R/`, `results/K1R/`), and its results are never pooled with K1's.

## 1. What has to be fixed

Evidence: `k1-pilot-6m.md`, second batch.

| # | Problem in K1 | Evidence | Kind |
|---|---|---|---|
| 1 | Marker + action already determine the outcome; the kind is not needed | Marked individuals fly / float / bounce / melt in all 12 XE cells, in 9/9 runs | Validity |
| 2 | The designated individual only ever does its flipping action | Unmarked designated individuals get a determined outcome wrong in four cells (5–94% on the wrong one) | Validity; the gate does not see it |
| 3 | XI falls towards 0 as the model learns to bind | 0.2–30 pp at C = 20%; 3 of 9 runs below 5 pp | Measurement |
| 4 | The competence gate does not cover binding | NF ≥ 95% with BK near 5% at 2M | Measurement |
| 5 | Some determined prefixes repeat in training at scale | G9 fails on R, XS and XS-far at 6M (2.4–2.7%) | Audit |
| 6 | Order noise | Paired SD 8.6 pp (interval 4.9–32); the order alone moves the NF crossing by 10–23% of D | Power |

Problems 1 and 2 are defects of the world. Problem 3 may not be: in this world the exception concerns one
individual, so a model that learns the world well *should* stop leaking. XI then measures how fast binding is
learned, not a lasting expectation. A new generator does not fix that by itself.

## 2. Proposed changes

**R1. Two eligible kinds per action, with opposite defaults.** The marked outcome is always the opposite of the
kind's default, so marker + action predicts it at exactly 50%.

| Action | Kind A: default → marked | Kind B: default → marked |
|---|---|---|
| throw | cookie: fell → flew | feather: flew → fell |
| water | stone: sank → floated | balloon: floated → sank |
| floor | cup: broke → bounced | coin: bounced → broke |
| sun | block: stayed → melted | snowball: melted → stayed |

The table of defaults does not change. With these eight kinds, every action also has non-flipping kinds of both
defaults (checked), though only one kind on the rare side for throw (balloon) and for sun (cookie).

**R2. Unmarked designated individuals also do other actions.** A third story shape, T3: the designated individual has
a placebo and does one or two non-flipping actions. T3 stories can never be exceptions; otherwise XE would stop being
underdetermined. The cost is a known asymmetry: a designated individual doing another action is always unmarked. So G6
and G7 compare exceptions only with T1/T2 rule stories, and the T3 asymmetry is reported apart.

**R3. Held-out kinds of both defaults.** XN-kind uses apple (fell) and leaf (flew), never marked in training. A model
that learned "reverse the rule" and one that learned a word per action then give different answers.

**R4. Held-out kind pairs** are drawn again for eight kinds, balanced by action and default.

**What stays:** the sentence structure, marker forms, matched rates, phase C, model, learning rate, competence
threshold, ±2 pp equivalence and 5 pp minimum effect.

## 3. Probes

- **RD (new, determined, gated):** an unmarked designated individual does a non-flipping action; every kind × action
  cell is reported. Gate ≥ 95%, as for the others.
- **BK and BQ (determined):** reported for every run. *Decision for the user:* whether they join the gate. My
  recommendation is yes for BK, at 80%, the level already used for "sustained".
- **XE, scored by cell and balanced by default.** Two indices replace the single mean:
  - *reversal*: probability of the non-default outcome, averaged with equal weight for both defaults;
  - *word bias*: the difference between cells whose default is the first outcome word and the others.
- **XN-kind** is scored the same way over apple and leaf.
- **XI** stays, as the binding measure.

What XE and XN-kind can separate:

| What the model learned | XE reversal | XN-kind reversal | Word bias |
|---|---|---|---|
| A fixed word per action (K1's shortcut) | near 50% | near 50% | large |
| "Magic reverses this kind's rule" | high | high | near 0 |
| A list of eight kind–outcome pairs | low | low | near 0 |

This is closer to the original question than XI: the data leaves the case open, and the answer need not go to
zero with more training. **XE's low noise in K1 is not evidence that this works:** it came from saturated cells.

## 4. Audit changes

| Gate | Change |
|---|---|
| G4 | Adds: no marked individual on a non-flipping action (also in T3) |
| G5 | Adds RD, per kind × action cell, ≥ 200 at 1% |
| G6, G7 | Exceptions against T1/T2 rule stories |
| G9 | Same 1% limit. Colliding probe items are drawn again against the final training set, instead of being accepted |
| **G13 (new)** | **Partial-cue tables.** For every determined probe, the best lookup on each proper subset of {marker, action, kind, role}. The subset without the kind must be ≤ 55% on marked stories |
| **G14 (new)** | **Coverage of role × kind × action.** Every cell of the world is either in training or on the list of cells left open on purpose |

G13 and G14 would each have caught problems 1 and 2 on CPU, before any training. They should be run on the current K1
data first: if they do not fail there, they are not doing their job.

## 5. Pilot and stopping rules

M, N and F only. Predictions are registered before each stage.

| Stage | Runs (6M, 5%) | GPU | Continue only if |
|---|---|---|---|
| 0 | Audit G1–G14 | 0 | Every gate passes |
| 1 | M, 3 initializations | ~1 h | Competence including RD in 3/3; word bias ≤ 10 pp; XE or XN-kind reversal between 5% and 95% in at least 2/3 |
| 2 | M, same initializations, second and third orders | ~2 h | Paired SD compatible with ≤ 25 seeds for 5 pp |
| 3 | N and F, 3 each | ~2 h | Reference values for the labels |

**One revision only.** If stage 1 fails, K1 closes with what it has taught, without a third world.

**Confirmatory cost after the pilot**, at 19.3 min per run: RE and ER at one rate with 25 seeds, 50 runs, about 16 h;
with M as third arm, 75 runs, about 24 h. The original plan (140 runs, 10 seeds) is about 45 h and is
underpowered at the noise measured for XI.

## 6. Open risks

- Eight exceptions instead of four halve the examples per kind. 6M stories may not be enough.
- The primary outcome (XE reversal, XN-kind reversal or XI) must be chosen before any RE or ER run, and no pilot of
  the new world exists yet.
- The order effect may be small and real but below 5 pp.
- T3 makes "another action" a cue for "not marked". It cannot lead to a wrong answer on a determined probe, but it may
  pull XE towards the default.
