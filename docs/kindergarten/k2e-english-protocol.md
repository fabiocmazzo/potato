# K2-E, ENGLISH control: protocol and predictions

Registered on 2026-12-19, **after** the results of BIND, BROKEN and TEXT (`k2e-results.md`) and before any ENGLISH
training. **No training is authorized yet.** Each run stores the SHA-256 of this file. After the first run this file does not
change; results go in another one.

## 1. Question

In K2-E no arm left the floor: `own`, `give` and `where` stayed at 49–53%, even with twice the TinyStories. **Can
anything taught in phase 1 take this model off the floor at the end of phase 2?** If not, the K2-E null says nothing
about transfer.

This is a test of the instrument. It is not evidence for or against symbolic transfer, and it does not reopen K2.

## 2. Data

- Every story of the BIND stream, translated: same events, order, misleading mentions and questions. The questions become
  text ("Who had the doll? It was John.").
- The words are those of the probes (32 names, 24 objects, 10 places), drawn again for every story. This is on purpose:
  the control gets its best chance, so a failure is informative.
- **No sentence form of the probes is used.** With entities replaced by their type, no sequence of five words inside a
  sentence is shared. Success therefore needs binding to carry over to new sentences, not a memorized template. In a
  pair, ignoring identity still gives 50%.
- 1M stories, 5,000 held out.
- **Audit** (`results/K2E/audit-english/`): five gates, all pass. The first version failed the no-shared-form gate: "the
  [object] in the [place]" was in both. Three sentences were rewritten and the gate was kept.

## 3. Runs

Seeds 1, 2 and 3. Phase 1: 3,000 steps of ENGLISH. Phase 2: the same 3,000 steps of TinyStories, batch by batch, as the other
arms with that seed. Same model, start, optimizer and schedule. All runs finish and are reported. About 16 minutes per
run, 0.8 GPU hours in total.

**Not matched:** a story takes about twice as many tokens as in BIND, so ENGLISH sees about half as many stories and
questions in the same steps. Equal compute is kept, not equal content.

## 4. Measures

- **S (primary):** accuracy on `own`, `give` and `where`, mean of the six cells and steps 2,600, 2,800 and 3,000. `move` is
  left out, because it can be solved without identity; it is reported.
- **Peak:** highest point of the seed-averaged curve of the same three families, also scored at steps 0, 50 and 100 of
  phase 2.
- Acquisition and retention on held-out ENGLISH questions. The answer must be the best of all 4,096 text tokens;
  accuracy among words of the right type is reported too. No embedding is put back here: the words stay in use.
- Real stories and validation loss, as before.

## 5. Reading rules

Applied in this order:

| Verdict | Condition | Next step suggested |
|---|---|---|
| **Sensitive** | S ≥ 60% on average and ≥ 55% in every seed | The test works; the barrier is between symbols and English. Mixed training is worth designing |
| **Sensitive but lost** | Otherwise, peak ≥ 60% | The test detects binding, which phase 2 then erases. The problem is retention, also for BIND |
| **Weak** | Otherwise, S or peak ≥ 55% | No claim; not worth more seeds by itself |
| **Insensitive** | Otherwise, and mean acquisition ≥ 80% | This model and test do not serve the question. **The K2 line ends** |
| **Inconclusive** | Otherwise, acquisition < 80% | The world was not learned, so the test was not tested |

There is no second attempt with other lengths or sentences. Reference for S: BIND 50.1%, BROKEN 50.1%, TEXT 51.4%.

## 6. Predictions

| | Prediction | Confidence |
|---|---|---|
| F1 | Acquisition ≥ 80% in 3/3 seeds | 60% |
| F2 | The three families are below 60% at step 0 of phase 2, before any TinyStories (many probe words are still untrained) | 65% |
| F3 | S < 60% | 80% |
| F4 | S is above TEXT's 51.4% | 55% |
| F5 | Final validation loss is between TEXT's (1.382) and BIND's (1.529) | 75% |
| F6 | Accuracy on its own questions is below 59% at step 3,000 in 3/3 seeds | 70% |

Expected verdict: insensitive or weak.

## 7. Limits

- The control shares words with the probes and BIND does not, so ENGLISH > BIND would not separate language from words.
- The sentences are written by hand, like those of the probes, and by the same author.
- One model size and one length of phase 1.
