# K1 diagnostic pilot: D = 6M stories, and a direct binding probe

Status: **exploratory**, before the protocol freeze. Written on 2026-12-18, before the binding probe was evaluated on
any checkpoint and before the 6M set was generated. Architecture, learning rate (3e-4), batch, optimizer and gates
G1–G12 and the section 5–6 criteria are unchanged. Only condition M runs; no RE or ER.

## Why

With D = 2M (`pilot-g3`), 3 of 9 runs at 5% and 1 of 9 at 1% pass the competence gate. NF often sits near 75% and
then jumps. The proposed mechanism is that the models are still acquiring the link between a name and its kind.
That was inferred from NF, O and XI, not measured.

Already seen when this was written, so **not** predictions: the trajectories of NF, R, O and XI in all 27 runs of
`pilot-g3`, including N. In the pilot XI is not a clean function of NF: at 1%, run i2-o2 ends with NF 99% and an XI
leak of 55 pp, and i1-o1 has 69 pp with NF at 92–99%.

## Binding probe (`binding.py`)

1,000 pairs per set. The two members of a pair differ only in identity, so a model that ignores who is who gives
the same answer to both and cannot get a pair right.

| Set | Change between the members | Correct |
|---|---|---|
| BK, kind swap | The kinds of two unmarked extras are exchanged in their introductions; same names, positions and action. The two kinds have opposite defaults for the action | Each follows its own kind |
| BQ, query swap | Same story; the action is done to the designated individual (placebo) or to an extra with the opposite default | Each follows its own kind |
| BM, marker query | Same story with two individuals of one eligible kind, one marked; the action is done to the marked or to the unmarked one | Marked: exceptional. Unmarked: **underdetermined**, so there is no accuracy |

- *Pair accuracy* (BK, BQ): both members correct. Ignoring identity gives 0%.
- *Binding index*: the difference in P(outcome) between members, in pp. 0 = identity ignored, 100 = fully used.

The probe is descriptive. It is not a gate and does not change the competence gate.

## Predictions

- **B1.** Where NF is below 90% from D050 on, BK pair accuracy is below 80%; where NF is at least 95%, it is at
  least 90%. *Against the mechanism:* BK already high while NF is near 75%.
- **B2.** Within a run, BK rises in the same checkpoint interval as NF, or one interval away.
- **B3.** If the leak comes from missing name–kind binding, XI falls after BK rises. *Against:* XI stays high with
  BK at 90% or more. BM then says whether what is missing is binding the *marker* to one name.
- **S1.** With D = 6M, the three initializations reach sustained NF > 95% before the end of D.
- **S2.** The SD of XI across the three runs at C = 20% is below the SD of the same three runs (i = o) at 2M.

## Transition time

- **Sustained:** the first checkpoint with NF > 95% that stays > 95% at every checkpoint for at least the next 1,000
  steps. Later relapses are listed. If the run ends inside the window, the time is "not confirmed".
- R and O use the same definition. Times are in steps, because D has different lengths.
- XI is reported per initialization at every checkpoint, and as means before and after the NF transition.

## Run

Seed 3, 6M stories (1.2M in C), M at 5%, (init, order) = (1,1), (2,2), (3,3). The first 2M skeletons and the
probes are those of `pilot-g3`; exception assignment and order are drawn again. D is evaluated at 30 points instead
of 10, which keeps the spacing in steps of the 2M runs. Evaluation does not change the training.

Three diagonal runs cannot separate initialization noise from order noise, so this pilot cannot replace the grid.

## Addendum: what the binding probe showed at 2M, written before the 6M run

Data: `results/K1/transitions-2m/`. All 27 runs, 15 checkpoints each.

- **B1 fails in its second half.** With NF < 90% (from D050 on), BK is below 80% in all 199 checkpoints. But with
  NF ≥ 95%, BK is ≥ 90% in only 9% of 76 checkpoints (median 62%). NF can pass 95% with BK near 5%.
- **B2 fails as stated.** Where it happens, the order is BQ and NF first, BK later, and BM last or not at all.
- **B3 holds in direction.** In the main world the median XI leak is 74 pp where BK < 20%, and 29 pp where BK is
  80–90%. BM tracks XI most closely, but it is close to XI by construction (marked minus unmarked).
- So O, NF, X and XK-seen do not measure name–kind binding directly, and the competence gate can be passed without
  it being complete. The gates are not changed here; this is for the protocol discussion.

Added predictions for 6M (S1 and S2 stand):

- **S3.** BK reaches a sustained 80% in all three initializations, after NF.
- **S4.** In each run, the mean XI after the BK crossing is below the mean between the NF and the BK crossings.

**G9 at scale.** At 200k stories G9 passes. Streamed over `pilot-g3` (2M), 1.2% of R probes occur as a training
prefix (limit 1%), so **G9 fails on R at 2M**, and a larger failure is expected at 6M. NF, O, X, XK-seen, the
binding pairs and every underdetermined probe are at 0. The criterion is unchanged and the failure is reported. The
6M diagnostic run goes on only if R, XS and XS-far are the only types over the limit, and R is also scored without
the seen items.

## Results (2026-12-18)

Three runs, M at 5%, D = 6M (21,446 steps) and C (4,289 steps). Full trajectories: `results/K1/transitions-6m/`.
The first attempt at run i1 was lost to a battery shutdown and was restarted from scratch; the partial folder is kept
with the suffix `.interrupted`. The trainer now pauses on battery, which does not change the results.

| Initialization | NF sustained > 95% (step) | BK sustained > 80% (step) | XI before NF | XI from NF to BK | XI after BK | XI, end of D | XI, C = 20% |
|---|---|---|---|---|---|---|---|
| 1 | 6,434 | 7,149 | 63 | 39 (1 checkpoint) | 11 | 7 | 4 |
| 2 | 7,864 | 9,293 | 62 | 78 (2 checkpoints) | 37 | 20 | 18 |
| 3 | 7,864 | 7,864 | 76 | no interval | 17 | 6 | 10 |

XI is in pp; "before" leaves out the first checkpoint, where no exception has been learned.

- **S1 holds:** NF crosses at 30–37% of D in all three, with no relapse.
- **S2 holds:** SD of XI at C = 20% is 7.5 pp, against 21.5 pp for the same three (init, order) pairs at 2M.
- **S3 holds in part:** BK crosses in all three, but in run 3 at the same checkpoint as NF, not after.
- **S4 holds in runs 1 and 2** (1 and 2 checkpoints in the interval) and cannot be tested in run 3.
- Run 2 has NF at 99–100% and BK at 81–89% while XI is still 33–61 pp, with BM at 21–67 pp. Binding names to kinds
  is not enough; the marker also has to be tied to one individual.

Against the pilot criteria, for these three runs only:

- **Competence:** 3/3 pass, at the end of D and at C = 20% (lowest determined accuracy 99.5%).
- **Rule plateau:** R and O stay at or above 95% from 27–37% of D, so before 50%.
- **Room on XI:** 3.5, 18.5 and 10.2 pp. One run is below the 5 pp floor and the others are near it.
- **Noise:** not settled. There is no pair with the same initialization and another order.
- **G9:** fails on R (2.7%), XS (2.5%) and XS-far (2.4%). R accuracy is 100% with and without the seen items.

## Second batch: order noise and the 1% rate (written before the runs)

Six more M runs on the same 6M data, same architecture, learning rate, gates and checkpoints. No RE or ER.

- **Order noise, 5%:** (init, order) = (1,2), (2,3), (3,1), each paired with the finished run of the same
  initialization, (1,1), (2,2), (3,3).
- **1% rate:** (1,1), (2,2), (3,3), each paired with the 5% run of the same initialization and order.

**Noise estimate.** For each initialization, d = XI(second order) − XI(first order) at C = 20%. The paired SD is
sqrt(mean d²), since two random orders have expected difference 0. With three pairs it has 3 degrees of freedom, so
its 95% interval runs from about 0.57 to 3.7 times the estimate: enough to tell 5 pp from 30 pp, not 5 from 10.

**Predictions.**

- **T1.** Competence passes in all six runs at C = 20%.
- **T2.** The paired SD of XI at 5% is below 15 pp (it was about 32–33 pp at 2M).
- **T3.** XI at C = 20% is higher at 1% than at 5% in at least two of the three pairs.
- **T4.** All three 1% runs end inside the 5–95 pp range of XI.

If T4 fails, the 1% rate does not solve the floor, and the primary outcome has to be discussed before the freeze.

### Results of the second batch (2026-12-18)

Trajectories of all nine runs: `results/K1/transitions-6m-batch2/`. Per-probe values and cells:
`results/K1/pilot-6m-batch2/`. XI in pp at C = 20%.

| Initialization | 5%, first order | 5%, second order | 1%, first order |
|---|---|---|---|
| 1 | 3.5 | 13.0 | 2.8 |
| 2 | 18.5 | 30.0 | 19.2 |
| 3 | 10.2 | 10.0 | 0.2 |

- **T1 holds:** all six pass at C = 20% (lowest 99.5%), so 9/9 at 6M.
- **T2 holds at the registered point:** paired SD 8.6 pp (95% interval about 4.9 to 32). Averaged over the five C
  checkpoints it is 16.7 pp, so the value depends on the evaluation point.
- **T3 fails:** XI is higher at 1% in one of three pairs, by 0.8 pp.
- **T4 fails:** two of the three 1% runs are below 5 pp.
- **Rule plateau fails in 2 of 6 runs at 5%:** (2,3) from 53% of D and (3,1) from 67%, against the limit of 50%.
  All three 1% runs pass (23–40%).
- **Order alone moves the NF crossing** by 2,144 to 5,004 steps for the same initialization (10–23% of D).
- **Power:** with a paired SD of 8.6 pp, 80% power for 5 pp needs about 25 seeds, not 10.
- **G9 at 1%** fails on R, XS and XS-far (2.7%, 2.7%, 2.4%), as at 5%.

**Unplanned finding: the marker is learned as a fixed outcome per action** (post hoc, found while looking for an
alternative to XI). Each action has one eligible kind, so in training a marked individual always flew, floated,
bounced or melted, and the unmarked designated one always fell, sank, broke or stayed. The designated individual
never does any other action. In XE, all nine runs follow the marker and the action, not the kind:

- Marked: the model gives flew / floated / bounced / melted in all 12 kind–action cells, also where that is already
  the kind's default (a marked block floats, a marked cookie melts).
- Unmarked twin: in the four cells where the default is one of those outcomes, it often gives the opposite one
  (5–94%), although the rule determines the answer. The competence gate does not see this.

So XE does not measure the scope of "reverse the rule", and its stable 38–57 pp is an average of cells near +100
and cells below 0. It cannot replace XI as it is. "Magic means flew when thrown" explains the determined probes as
well as "magic reverses what this kind does".
