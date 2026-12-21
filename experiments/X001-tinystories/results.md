# X001 — results (seed 100, exploratory)

One model, one seed, run on 2026-12-16 on the local RTX 4060 Laptop (10,000 steps, about 1 hour). The plan and the
expectations are in `plan.md`, written before training. Numbers: `results/X001/train-log.jsonl`,
`results/X001/step-010000.json`, continuations in `results/X001/step-010000.continuations.md`.

**Read with care.** Turning the slots off at test time measures how much this trained model depends on them, not
whether a Transformer of the same size without slots would be worse. The model co-adapted to the slots; a
model trained without them could do as well. That comparison was left out on purpose (no comparison arms).

## During training (same 1,024 validation windows)

| Step | on | off | other | off − on | other − on | gates (tanh g) |
|---:|---:|---:|---:|---:|---:|---|
| 500 | 2.505 | 2.507 | 2.509 | 0.002 | 0.003 | 0.025, −0.005, −0.022 |
| 1,000 | 1.884 | 1.895 | 1.903 | 0.010 | 0.018 | 0.028, −0.002, −0.018 |
| 2,000 | 1.618 | 1.638 | 1.653 | 0.020 | 0.036 | 0.030, −0.011, −0.022 |
| 4,000 | 1.459 | 1.483 | 1.504 | 0.024 | 0.045 | 0.032, −0.015, −0.028 |
| 6,000 | 1.377 | 1.405 | 1.428 | 0.028 | 0.051 | 0.033, −0.017, −0.031 |
| 8,000 | 1.321 | 1.353 | 1.381 | 0.032 | 0.060 | 0.036, −0.021, −0.036 |
| 10,000 | 1.295 | 1.329 | 1.355 | 0.034 | 0.060 | 0.037, −0.023, −0.040 |

The dependence on the slots grew through the whole run and had not levelled off at the end.

## After training (step 10,000, first story of 1,024 validation windows)

Loss by class of the predicted token (nats per token):

| Class | Tokens | on | off − on | other − on |
|---|---:|---:|---:|---:|
| Name, first mention | 1,487 | 2.005 | +0.032 | +0.029 |
| Name, later mention | 9,031 | 0.780 | +0.039 | +0.084 |
| Pronoun | 16,326 | 0.931 | +0.020 | +0.063 |
| Other | 176,968 | 1.382 | +0.038 | +0.063 |
| All | 203,812 | 1.323 | +0.037 | +0.065 |

Binding of slots to characters (1,267 characters with at least 3 mentions):
- the slot that writes a character's mentions most often covers 37.7% of them, against 31.7% for as many random
  positions of the same story (quantiles 22%, 33%, 57%);
- when the next token is a later mention of a name written in an earlier chunk, the slot the model reads most
  is one that wrote that name 25.3% of the time (8,018 cases), against 22.7% if it read uniformly.

Transplant (57 pairs; from token 128 on, story A gets the slots of story B): mean log-probability of the first token
of A's names went from −11.50 to −11.67, that of B's names from −13.29 to −13.08. B's names gained 0.20 nats, about
11% of the 1.79-nat gap between the two.

Name detection is a heuristic (a capitalized word not at the start of a sentence); it lets in some words such
as "She" after a quote and "Wednesday".

## Expectations against results

| Expectation (plan.md) | Result | Held? |
|---|---|---|
| A gate opens, \|tanh g\| > 0.1 | 0.037, 0.023, 0.040 | No. But the slots were used anyway (next line): the read's output projection can grow, so the gate alone was a poor measure of use. |
| `off` costs < 0.05 nats at the end | 0.034 | Yes |
| The cost of `off` falls on later name mentions and pronouns, at least twice the average | names +0.039, pronouns +0.020, average +0.037 | No: the cost is spread over all tokens |
| `other` hurts more than `off` | 0.060 vs 0.034 | Yes |
| Binding partial: < 60%, above the random baseline | 37.7% vs 31.7% | Yes, but barely above the baseline |
| Transplant raises B's names by less than the gap | +0.20 of 1.79 | Yes |

## Reading

- The model uses the slots and they hold something specific to the story: reading another story's slots costs
  almost twice as much as reading none, and the cost on later name mentions doubles (+0.084 against +0.039).
- They do not hold characters as separate entities. Slot writes follow a character barely more than they follow
  random tokens, and reads find the slot that wrote a name barely more often than chance. The slot memory works as
  a summary of the story spread over slots, not as one slot per entity.
- This was to be expected from what X001 changes relative to D000: there the role of each slot in each event is
  given; here each slot must find its entity alone, and nothing in next-token loss rewards one-slot-per-character.
  It agrees with D002's plan to give the name-to-entity link and leave learned links to D003.
- In the continuations, slots on and off both give fluent stories that keep the names of the prompt (sample 3:
  Peter and Anna; 4: Lily and Tim). No difference is obvious to the eye.

## Not done

- A Transformer of the same size without slots (would say whether the slots improve the model or are only used).
- The probe on earlier checkpoints (all ten are kept in `runs/x001-s100/`).
- Other seeds.

## Follow-up: does reading the slots narrow the story? (registered 2026-12-16, before running)

**Prompted by** a user observation with `just compare`: two prompts differing only in the toys ("red balloon /
blue ball" vs "red kite / blue balloon") gave identical greedy continuations for 200 tokens with the slots on,
and different ones with the slots off. One pair proves nothing; this measures it.

**Setup** (`narrowing.py`, step 10,000 checkpoint, no training):
- Prompts: the first 64 tokens of validation stories (two whole chunks, so the slots already hold the prompt when
  generation starts). Edited prompts swap every occurrence of one concrete noun for another, both single tokens,
  so the two prompts have the same length.
- Continuations of 160 tokens, greedy, with the same slot identifiers for both prompts of a pair; the template
  and repetition measures also with sampling (t = 0.8, top-40).
- Slots `on` against `off`. `off` was never seen in training, so extra variety under `off` may be noise rather
  than sensitivity; the teacher-forced measure (b) is the least exposed to that.

**Measures and predictions** (differences on − off, paired bootstrap 95% intervals over prompts):
- (a) Divergence: first generated token at which the continuations of the two prompts of a pair differ.
  Prediction: later with the slots on.
- (b) Sensitivity, teacher-forced: both prompts followed by the story's real continuation (128 tokens); mean
  Jensen–Shannon divergence between the two next-token distributions. Prediction: smaller with the slots on.
- (c) Detail kept: share of continuations of the edited prompt that mention the new noun. Prediction: lower with
  the slots on.
- (d) Template: mean pairwise Jaccard similarity of word-trigram sets between continuations of different
  prompts. Prediction: higher with the slots on.
- (e) Repetition: share of continuations in which some word 4-gram occurs 3 or more times. Prediction: no
  difference (interval includes 0).

A prediction counts as supported when the interval excludes 0 in the predicted direction (for (e), when it
includes 0).

### Results (200 pairs; `results/X001/narrowing.json`)

| Measure | on | off | on − off (95% interval) | Prediction | Held? |
|---|---:|---:|---|---|---|
| (a) Divergence, mean token (median) | 20.4 (9) | 21.3 (8) | −0.9 (−6.4, +4.5) | later with on | No difference |
| (a) Pairs that never diverge in 160 tokens | 3.5% | 3.5% | | | |
| (b) Teacher-forced JS divergence | 0.00791 | 0.00831 | −0.00039 (−0.00051, −0.00029) | smaller with on | Yes, but 5% smaller |
| (c) Edited prompt's new noun mentioned | 45.5% | 46.0% | −0.5 pt (−6.5, +5.5) | lower with on | No difference |
| (d) Template, greedy (trigram Jaccard) | 0.0059 | 0.0075 | −0.0016 (−0.0024, −0.0008) | higher with on | No: the opposite |
| (d) Template, sampled | 0.0036 | 0.0039 | −0.0003 (−0.0008, +0.0003) | higher with on | No difference |
| (e) Repetition, greedy | 19.5% | 16.0% | +3.5 pt (−3.5, +10.5) | no difference | Yes |
| (e) Repetition, sampled | 5.5% | 6.5% | −1.0 pt (−5.5, +3.5) | no difference | Yes |

**Not registered, run afterwards:** the user's prompt was shorter than one chunk, so the same measures were
repeated with 24-token prompts (`results/X001/narrowing-prompt24.json`). Same picture: divergence 7.8 vs 9.2
tokens (−1.4, interval −3.7 to +0.4), new noun kept 52.0% vs 52.5%, JS 4% smaller with on, template and
repetition with intervals that include 0.

**Reading.** The slots do not narrow the story in a way these measures can see. With the slots on, the model is
about 5% less sensitive to a one-noun edit, measured on the real text, but the edit is kept in the continuation
as often, continuations part at the same point, and the stories are not more alike (greedy ones are slightly
less alike). Identical greedy continuations for two edited prompts happen in 3.5% of pairs with or without the
slots, so the observed pair is most likely one of those: greedy decoding locks onto the most likely story, and
a one-noun change sometimes does not move it.
