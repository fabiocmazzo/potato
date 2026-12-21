# K2-E — exploratory continuation of K2: protocol and predictions

Registered on 2026-12-19, before any K2-E run and before any K2 or K2-E model was trained or scored on TinyStories.
Every run stores the SHA-256 of this file. **Results go in another file; this one does not change after the first run.**

## 1. Status

K2 is closed: it failed its acquisition gate (BIND 89.1%, gate 95%; `k2-minimal-design.md`, sections 11 and 12). K2-E
continues **knowing that result**. The 95% gate is dropped for K2-E only, because 89.1% against 59% for the best shortcut
shows that there is something to transfer. This loosens a criterion after seeing a number, so:

- K2-E is exploratory. No result of it confirms transfer, and none turns K2 into a pass.
- A null is weaker than in K2: incomplete acquisition becomes one more possible explanation.

## 2. Question

Same as K2: does a first stage on a symbolic world with persistent identity (BIND) improve entity binding in English
more than the same stage with identity broken (BROKEN)? Second question, new: **does the symbolic competence survive
while English is learned?**

## 3. Runs

| | |
|---|---|
| Arms and seeds | BIND and BROKEN, seeds 1, 2 and 3 (seed 100 was used in stage A) |
| Phase 1 | 3,000 steps of the arm's symbolic stream |
| Phase 2 | 3,000 steps of TinyStories, identical in both arms for a given seed |
| Order | BIND-1, BROKEN-1, BROKEN-2, BIND-2, BIND-3, BROKEN-3 |

Data, model, optimizer, schedule, probes and scoring are K2's, imported without changes. All six runs finish and enter
the analysis, whatever BIND reaches in phase 1. No early stopping and no extra seeds. A run interrupted by the machine
starts again from zero with the same seed; its folder is kept aside.

## 4. Measures

1. **Primary (as in K2):** BIND − BROKEN in binding accuracy on the counterfactual English pairs, averaged over the eight
   cells and steps 2,600, 2,800 and 3,000. 50% = identity ignored.
2. **Independent check (as in K2):** balanced name choice in real stories, same steps.
3. TinyStories validation loss along phase 2.
4. **Acquisition:** both symbolic question sets at the end of phase 1. Reported, not a gate.
5. **Retention (new):** the same held-out symbolic questions, at steps 0, 10, 25, 50, 100, 200, 400, 800, 1,200, 1,600,
   2,000, 2,400, 2,600, 2,800 and 3,000 of phase 2, for both arms and both question sets.

### How retention is measured, and what it does not show

- Phase 2 gives the symbol embeddings no gradient, but weight decay shrinks them. Each measurement puts back their values
  of the end of phase 1, scores, and then undoes it. A CPU check confirms that training is bit-identical with and without
  the measurement (`test_retention.py`).
- It is therefore the retention of the **blocks**, read through the original symbols. Tested without any symbolic
  rehearsal or re-adaptation.
- A high score shows that the competence survives. **A low score does not show that it was erased:** the blocks may
  still hold it in a form that the old symbols no longer reach. Telling these apart needs a relearning test on the saved
  checkpoints. It is not part of this protocol.
- References: 59% is the best shortcut on BIND's questions; a BROKEN model scored about 42% on them in stage A.

## 5. Reading rules

**Signal (K2's rule, unchanged):** BIND − BROKEN positive in 3/3 seeds and ≥ 5 points on average, with measure 2 in the
same direction. With three seeds this is a reason to run a confirmation on new seeds, not a confirmation.

**Retained:** mean BIND accuracy on its own questions at step 3,000 above 59%. **Half-life:** first measured step where
BIND has lost half of its step-0 advantage over 42%.

| | Retained | Not retained |
|---|---|---|
| **Signal** | Both coexist; a confirmation is worth its cost | Transfer happened early or through a changed form; see the trajectory |
| **No signal** | The competence is there and English does not use it | Overwritten or unreachable before it could help; says little about structure that lasts |

If both arms stay within 2 points of 50% in `own`, `give` and `where`, the outcome is called **floor**, not "no
transfer".

## 6. Predictions

| | Prediction | Confidence |
|---|---|---|
| E1 | BIND ends phase 1 between 85% and 93% in 3/3 seeds; BROKEN ≤ 42% on its own questions in 3/3 | 80% |
| E2 | The signal rule is **not** met | 80% |
| E3 | The mean primary difference is between −1 and +5 points | 80% |
| E4 | `own`, `give` and `where` stay below 55% in both arms at the end (mean over seeds) | 70% |
| E5 | Measure 2 differs by less than 1 point on average between the arms | 75% |
| E6 | Final validation loss differs by less than 0.01 on average | 75% |
| E7 | BIND's symbolic accuracy is below 59% at step 3,000 in 3/3 seeds (not retained) | 80% |
| E8 | Half of BIND's advantage is gone by step 200 | 65% |

Overall expectation: the symbolic competence is lost quickly and little or nothing shows in English.

## 7. TEXT: what it adds and what it costs

TEXT replaces phase 1 with 3,000 steps of other TinyStories. From measured speeds (0.235 s per step; about 8 s per
English evaluation and 2 s per retention measurement):

| | Runs | GPU |
|---|---|---|
| BIND and BROKEN, 3 seeds | 6 | about 2.6 h |
| TEXT, the same 3 seeds | +3 | **about +1.3 h (+50%)** |

- It answers whether the symbolic stage is worth its compute, and whether more English alone moves the probe. It does not
  enter the primary contrast.
- The cost is the same now or later: seeds, data and code are fixed, so a later TEXT is still paired. Running it later
  saves 1.3 h only if it turns out not to be needed.
- The risk of deciding later is choosing after seeing the result. So it is settled here: if TEXT is run, it uses exactly
  this recipe, seeds 1 to 3, and is always reported. Prediction E9 (70%): TEXT has a lower final loss than BIND, by more
  than 0.02, and its binding accuracy is within 3 points of BIND's.

TEXT is not part of the authorized runs.
