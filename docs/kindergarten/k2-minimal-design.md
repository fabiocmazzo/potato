# K2 — minimal design: does learned structure transfer to TinyStories?

Status: **closed on 2026-12-19. Stage A failed its acquisition gate (section 11), so stages B to D were not run.**
Sections 1 to 9 are the design of 2026-12-18; section 10 says what changed and why; section 12 records the closure.

## 1. Question

Does a short stage on a symbolic world where entities keep their identity improve **entity tracking** in a small
language model later trained on TinyStories, beyond (a) an equally structured stage without persistent identity and (b)
the same compute spent on more TinyStories?

One competence only: who has what, and where it is. No kinds, rules or exceptions.

## 2. Feasibility, measured

`experiments/K2-structure-transfer/feasibility/`, `results/K2/feasibility/`. Inference on saved checkpoints and
a one-minute speed test; not a K2 result.

**There is room.** 2,400 counterfactual pairs in TinyStories language (four families, with and without three filler
sentences). The two contexts of a pair differ only in who has what. Accuracy is 50% if identity is ignored.

| Steps of TinyStories | X001 | X002-B |
|---|---|---|
| 1,000 | 50% | 54% |
| 3,000 | 60% | 62% |
| 5,000 | 60% | 56% |
| 10,000 | 59% | 61% |

- Both models stay near 60% from step 3,000 to 10,000. More of the same text does not help in this range.
- In the simplest family ("Ben had a book. Bob had a drum. […] Ben played with the"), X001 puts 86–93% of the
  probability on the two objects and picks the right one 52% of the time. It knows the format; it lacks the binding.
- After step 3,000, single families still move by up to 23 points between checkpoints, so one family or one checkpoint is not a usable outcome.
- Limits: two models, one seed, templates written by hand in one sitting, models with slots.

**Speed.** A slot-free Transformer (6 layers, d = 256, 6.0M parameters, context 512, batch 64) runs at 0.17 s per
step, 191k tokens/s, 3.4 GB. The real block uses rotary positions and an explicit mask, so it may be slower.

## 3. Arms

Every arm has a phase 1 and the same phase 2. **Only the content of phase 1 changes.**

| Arm | Phase 1 (1,000 steps, 33M tokens) | Phase 2 (3,000 steps, 98M tokens) |
|---|---|---|
| **BIND** | Symbolic world, identities persist | TinyStories |
| **BROKEN** | The same sequences, with the individual at each mention drawn again from those in the story | the same |
| **TEXT** | More TinyStories, from stories phase 2 never uses | the same |
| **NONE** | nothing | the same |
| *ENGLISH (conditional)* | The same world written in TinyStories English | the same |

| Contrast | What it answers | Controls for |
|---|---|---|
| **BIND − BROKEN (primary)** | Is it identity, and not generic structure? | Compute, tokens, templates, vocabulary, warm-up |
| BIND − TEXT | Is it worth its compute? | **Computational budget** |
| BIND − NONE | Any gain for the same natural text? | **Natural-language budget** |
| BROKEN − NONE | How much any structured stage gives | Optimization |

ENGLISH is the sensitivity control. It runs only if BIND − BROKEN shows nothing: if ENGLISH does not move the probe
either, the null says nothing about transfer.

## 4. Content controls

- **No shared words.** The symbolic stage uses 256 reserved token ids that never occur in TinyStories. Any gain
  cannot be a learned word. In the symbolic arms, phase 1 predicts only over those ids, and the text embeddings
  return to their initial values at the start of phase 2.
- **BROKEN keeps** the event templates, lengths, token counts and number of individuals. It loses only the link
  between mentions. It still teaches copying names from the context, so the contrast isolates binding from copying.
- **Symbolic world:** 2–4 individuals, 2–4 objects, 2–4 places; events give, take, put and move; questions inside the
  sequence about holder and place. Pseudo-names are drawn again for every story.
- **Audit on CPU:** simple rules (last name, last name seen with the object, first holder) must answer ≤ 60% of the
  questions. The project's D000 data had a shortcut of this kind.

## 5. Training

- The X001 pipeline: tokenizer, story windows, AdamW, batch 64, context 512, checkpoints.
- Model: X001's six blocks **without the slot memory**. This tests the data, not the architecture. POTATO-B with slots
  is a later arm, only if there is an effect.
- Each phase has its own optimizer, warm-up and cosine (1e-3 to 1e-4). Phase 2 is identical in every arm, including
  the order of the batches.
- Seeds are paired: same initialization and same phase 2 across arms.
- 3,000 steps in phase 2, because the probe stops improving there in the saved models.

## 6. Measures

1. **Primary: binding accuracy** on the counterfactual pairs, averaged over the eight cells and over the last three
   evaluations of phase 2 (steps 2,600, 2,800 and 3,000). The final probe set is written before training, with new
   templates and 1,000 pairs per cell. No template from section 2 is reused.
2. **Independent check on real text:** in validation stories with two or more names, the probability of the right name
   at a later mention against the other names of the story. This uses none of our templates.
3. Loss on TinyStories, total and by token class, along phase 2.
4. **Manipulation check:** at the end of phase 1, BIND answers the symbolic questions at ≥ 95%, and BROKEN stays at
   chance. If BIND does not learn its world, there is nothing to transfer and the runs stop.

"Transfer" is claimed only if measures 1 and 2 go in the same direction.

## 7. Stages, cost and decisions

Times from the measured speed, plus about 10% for evaluation. Real block speed is checked first.

| Stage | Runs | GPU |
|---|---|---|
| A. Manipulation check, phase 1 only | BIND, BROKEN | ~0.1 h |
| B. Four arms × 3 seeds | 12 | ~2.4 h |
| C. ENGLISH, only if B shows nothing | 3 | ~0.6 h |
| D. Confirmation, only if B shows a signal: 7 new seeds | 28 | ~5.5 h |

With three seeds, B only detects differences of about three paired SDs or more, so it is exploratory: it estimates the
noise and the direction. D tests the hypothesis on its seven seeds alone (80% power for about 1.3 SD).

| Outcome of B | Reading | Next |
|---|---|---|
| BIND > BROKEN and BIND ≥ TEXT | Structure transfers and is worth its compute | D |
| BIND > BROKEN but BIND < TEXT | It transfers, but text is the better use of compute | D, with a smaller claim |
| BIND ≈ BROKEN, both > NONE | Generic structure or optimization | Stop; reported as such |
| No difference; ENGLISH moves the probe | No transfer across vocabularies in this setting | Stop |
| No difference; ENGLISH does not move it | Insensitive test | Stop, without a conclusion on transfer |

**Signal for D:** BIND − BROKEN positive in 3/3 seeds and ≥ 5 points on average, with measure 2 in the same
direction.

## 8. Predictions (to be confirmed before stage A)

- P1. BIND passes the manipulation check.
- P2. BIND − BROKEN is positive but below 5 points.
- P3. TEXT − NONE is below 3 points (the plateau of section 2).
- P4. Total TinyStories loss: TEXT is best; BIND and BROKEN differ by less than 0.01.

## 9. Risks

- **The disjoint vocabulary may be too strict.** It is the cleanest test, and the one most likely to give a null.
- The effect may exist early in phase 2 and fade. The trajectory is reported, but the primary point does not move.
- Transfer may depend on the length of phase 1. Only one length is tested.
- One model size, one corpus, one symbolic world.

## 10. Implementation (2026-12-19, CPU only)

`experiments/K2-structure-transfer/`: `symbolic.py` (the two symbolic streams), `symbolic_checker.py` and
`probe_checker.py` (independent readers), `shortcuts.py`, `probes.py`, `data.py`, `model.py`, `train.py`, `audit.py`,
`test_wiring.py`, `baseline.py`. Data in `data/K2/` (out of git): 1M symbolic stories, 72M tokens per stream.

### Changes from sections 3 to 6

1. **BROKEN permutes every type of entity**, not only the individuals. With objects and places left alone, "the key is
   in the box" would still be trackable, and BROKEN would teach binding for four of the eight probe cells. The mentions
   of each type are permuted inside the story, so the token counts of every story are identical to BIND's.
2. **Two or three sentence forms per transfer, in both orders** (giver first, receiver first; origin first,
   destination first), and 0 to 2 misleading mentions before a question. The first version failed its own shortcut
   check: the mention before the last answered 74% of the questions.
3. **The English templates are balanced by position.** In the feasibility check they were not, so part of its 60% came
   from shortcuts such as "the last place mentioned". Section 10's baseline replaces section 2's.
4. **Measure 2 is balanced.** In real stories the right name is usually not the last one mentioned (74% of the items),
   because a pronoun is used for that one. "Balanced" gives equal weight to both cases.
5. **Real stories also present in the training file are dropped.** The audit found 77 in 5,000, over its 1% limit.
6. **ENGLISH is not written yet**; it is only needed if stage B shows no difference.

### Audit

12 gates, all pass (`results/K2/audit/`): 1M stories re-read with no error and 2,998 of 2,998 injected errors
caught; BIND and BROKEN matched story by story; best shortcut 58.9% on BIND (limit 60%); tracking the state in BROKEN
gives 36–38%, no better than shortcuts (37–40%); no shared token ids; the 8,000 pairs differ in exactly two traded
tokens, position shortcuts at 47–53%, and none of their states occurs in the training text; phase 2 is identical
across arms. Wiring checks on toy models pass (`test_wiring.py`).

### Baseline on the final probes

Saved models with slots, inference only (`results/K2/baseline.json`). Accuracy in %, mean of both distances:

| Model | Steps | own | give | where | move | Mean | Real stories, balanced |
|---|---|---|---|---|---|---|---|
| X001 | 3,000 | 51.8 | 51.3 | 49.3 | 67.0 | 54.8 | 89.4 |
| X001 | 10,000 | 52.4 | 52.3 | 51.1 | 73.2 | 57.3 | 92.1 |
| X002-B | 3,000 | 52.0 | 49.5 | 50.6 | 65.5 | 54.4 | 89.3 |
| X002-B | 10,000 | 52.2 | 50.5 | 51.4 | 73.9 | 57.0 | 91.8 |

- Binding is almost absent in three of the four families. There is ample room above, and a **floor risk**: if no
  arm leaves 50%, a null says little. ENGLISH is the control for that case.
- `move` is the exception: only one object is present, and "from" and "to" are enough to solve it.
- Measure 2 has little room (about 90%). It can contradict a gain, but it may be too coarse to confirm a small one.

### Rule for stage A (approved by the user on 2026-12-19, before any run)

Binding arrived late in K1: 82 to 293M tokens in the 6M runs. Phase 1 has 33M, in a much denser world. So:

1. BIND and BROKEN, phase 1 only, 1,000 steps, with a seed that stage B will not use (100).
2. **Pass:** BIND ≥ 95% on the held-out questions, and BROKEN ≤ 42% on its own stream (best shortcut 39.5%).
3. If BIND fails, **one** more attempt at 3,000 steps. If it passes, all arms use 3,000 steps in phase 1, TEXT included,
   and stage B goes from about 2.4 h to about 3.3 h.
4. If it fails again, K2 stops.

The length is chosen on the symbolic task alone, before any TinyStories result. Cost: about 6 minutes, or 23 with the
second attempt, plus evaluation.

## 11. Stage A result (2026-12-19): FAIL, K2 stops by its own rule

`results/K2/stage-a/`. Seed 100, phase 1 only. No model was trained or scored on TinyStories.

| Attempt | BIND, own questions (needs ≥ 95%) | BROKEN, own questions (needs ≤ 42%) |
|---|---|---|
| 1,000 steps | 74.2% | 38.2% |
| 3,000 steps | **89.1%** (WHO 88.3, WHERE 91.7, WHAT 86.1) | 38.0% |

- BIND did learn to track: 89% against 59% for the best shortcut. It did not reach the level set beforehand.
- It was still rising slowly when the schedule ended (88.0% at step 2,200, 89.1% at 3,000), with the learning rate
  near its minimum. Whether a longer phase 1 reaches 95% is not known.
- **Errors at 3,000 steps** (post hoc, `errors.txt`): misleading mentions explain few of them (123 of 1,973). Most
  answers (1,445) are an entity of the right type, from the same story, that was never tied to the object by an event, or
  for WHAT another object. Accuracy is lowest for objects mentioned only once or twice, not for those that changed hands
  most. No cause was tested.
- **Cost was underestimated.** The real model runs at about 0.23 s per step, not 0.17, and 3,000 steps take 12.8 minutes
  with evaluations. With 3,000 steps in both phases, stage B would take about 4.5 to 5 h (not 3.3), and stage D about
  10.5 h.

The criterion is not changed. Any continuation needs a new rule, registered as an amendment before any TinyStories
result exists.

## 12. Closure (2026-12-19)

K2 is closed, by the user's decision and by its own rule: BIND reached 89.1% in the second and last attempt, below the
95% gate. The gate, the results, the code and the checkpoints stay as they are. **K2 gives no answer about transfer:**
nothing was trained or scored on TinyStories.

An exploratory continuation, **K2-E**, has its own protocol (`k2e-protocol.md`), code and results folders. Nothing found
there changes this verdict or counts as a pass of K2.

## 13. End of the K2 line (2026-12-19)

K2-E ran BIND, BROKEN, TEXT and the ENGLISH control, three seeds each (`k2e-results.md`). BIND − BROKEN gave no signal, and
the control came out **insensitive**: a model taught the same world in English also ended at 50%. By the rule registered
before that run, and by the user's decision, the K2 line ends here.

**The question of section 1 stays open.** K2 and K2-E do not show that structure fails to transfer. They show that this
model, recipe and probe cannot answer it. Mixed training would be a new question, with its own design.
