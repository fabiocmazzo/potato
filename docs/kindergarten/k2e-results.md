# K2-E — results (2026-12-19)

Exploratory. Protocol and predictions: `k2e-protocol.md` (unchanged; its hash is the same in the six runs). Output:
`results/K2E/k2e.json`. K2 stays closed as failed. TEXT, authorized before any result was read
(`results/K2E/authorization-text.md`), is in the last section.

## Verdict under the registered rules

**No signal, not retained, floor.** In `own`, `give` and `where` both arms stay within 2 points of 50%, so by the
protocol the outcome is "floor", not "no transfer".

| BIND − BROKEN | Seed 1 | Seed 2 | Seed 3 | Mean | SD |
|---|---|---|---|---|---|
| Binding accuracy (primary), points | −0.7 | +3.6 | +1.1 | **+1.4** | 2.1 |
| Real stories, balanced, points | +0.9 | +0.1 | +1.9 | +0.9 | 0.9 |
| Validation loss at step 3,000 | −0.027 | −0.018 | −0.010 | **−0.018** | 0.009 |

| Binding accuracy, % | own | give | where | move |
|---|---|---|---|---|
| BIND | 50.1 | 50.9 | 49.4 | 63.4 |
| BROKEN | 50.0 | 50.9 | 49.4 | 58.1 |

The whole primary difference comes from `move`, the family that "from" and "to" are enough to solve, with one
object present. It varies by seed (−5.6, +13.7, +7.7).

## Acquisition and retention

BIND ended phase 1 at 89.3, 89.2 and 88.0% on its own questions; BROKEN at 38.3, 38.6 and 37.7%.

| Step of phase 2 | 0 | 50 | 100 | 200 | 400 | 800 | 3,000 |
|---|---|---|---|---|---|---|---|
| BIND, own questions, mean % | 88.8 | 85.6 | 81.1 | 33.3 | 13.4 | 8.4 | 3.3 |

- The loss is concentrated between steps 100 and 200, when the learning rate reaches its maximum.
- BROKEN also falls on its own questions, from about 38% to 7–13%. Picking any entity of the right type from the story
  would score far more than 3%. So the models stop answering with the story's entities at all: **what is lost is not
  specific to binding**, and may be only access through the old symbols. The measure cannot tell.
- English binding was still at 50% in every run at step 400, when the symbolic score was already below 20%.

## Predictions

| | Outcome |
|---|---|
| E1 acquisition, E2 no signal, E3 size, E4 three families below 55%, E5 real stories, E7 not retained, E8 half lost by step 200 | held |
| **E6** final loss differs by less than 0.01 | **failed**: BIND is better by 0.018, in 3/3 seeds |

E5 held narrowly (0.94 against a limit of 1).

## Reading

- The probe could not show transfer in three of its four families, because no model learned them at this budget.
- BIND helped later English learning slightly more than BROKEN: lower loss in 3/3 seeds, and the same direction in real
  stories. This was not the registered hypothesis, has three seeds, and no cause was tested. It is not evidence of
  binding transfer.

## TEXT (seeds 1 to 3)

Phase 1 is 3,000 steps of other TinyStories, so TEXT has seen twice as much English.

| Mean of 3 seeds | BIND | BROKEN | TEXT | BIND − TEXT, per seed |
|---|---|---|---|---|
| Binding accuracy, % | 53.5 | 52.1 | **55.6** | −4.1, −0.3, −1.9 |
| Real stories, balanced, % | 87.5 | 86.6 | **90.7** | −3.7, −3.5, −2.2 |
| Validation loss | 1.529 | 1.547 | **1.382** | +0.150, +0.155, +0.135 |

| TEXT, binding accuracy, % | own | give | where | move |
|---|---|---|---|---|
| | 50.6 | 52.9 | 50.7 | 68.0 |

- The symbolic stage is **not worth its compute** here: TEXT is better on all three measures in 3/3 seeds. BIND's loss
  advantage over BROKEN (0.018) is about a tenth of TEXT's (0.165).
- **E9 held:** TEXT's loss is lower by 0.147 (predicted > 0.02) and its binding accuracy is within 3 points of BIND's.
- Twice the English barely moves `own`, `give` and `where` either. More TinyStories at this scale does not take the
  probe off the floor. Whether anything does, in this model, is unknown; that is what the ENGLISH control would test.

Final count: 8 of 9 predictions held (E6 failed). The nine runs took about 2.3 GPU hours.

## ENGLISH control (seeds 1 to 3): INSENSITIVE

Protocol: `k2e-english-protocol.md` (unchanged; same hash in the three runs). Output: `results/K2E/english.json`. About
0.9 GPU hours.

| | Seed 1 | Seed 2 | Seed 3 | Mean | Rule |
|---|---|---|---|---|---|
| Own questions, end of phase 1, % | 92.7 | 95.3 | 90.1 | **92.7** | ≥ 80: learned |
| `own`, `give`, `where`, end of phase 2, % (S) | 50.5 | 50.0 | 49.9 | **50.1** | < 55 |
| The same, before TinyStories (step 0), % | 51.5 | 59.3 | 50.5 | 53.8 | peak of the curve, < 55 |
| Own questions, end of phase 2, % | 21.0 | 17.2 | 14.6 | 17.6 | |

- The model learned the world in English, with the words of the probes, and still ends at 50%. So the K2-E null **says
  nothing about whether structure transfers**. By the registered rule, the K2 line ends.
- **Two separate failures, both visible:**
  1. *Little generalization to new sentences.* Before any TinyStories, 92.7% on its own sentence forms became 53.8% on the
     probes. Many probe words were still untrained at that point, so this is not clean evidence of memorized forms. Seed 2
     reached 59.3% (72% in `give` without filler), so the probe is not impossible; it was lost by step 100.
  2. *Forgetting.* Own questions fell from 92.7% to 20% by step 100 and 14% by step 200. Here the words stay in
     use and nothing is put back, so unlike in BIND this is a loss of the behavior itself, not of access through old
     symbols. Whether it could be relearned quickly was not tested.
- Final validation loss 1.524, against BIND 1.529, BROKEN 1.547 and TEXT 1.382. Real stories 87.4%, as BIND.
- Predictions: F1, F2, F3, F5 and F6 held. **F4 failed**: S is below TEXT's 51.4%, not above.

## What K2-E leaves

Learning a competence first and TinyStories afterwards, with this model, recipe and length, does not keep it, not even in the same
language. This is about the two-phase recipe. It does not test symbols and English mixed in the same training,
larger models or a smaller learning rate in phase 2.
