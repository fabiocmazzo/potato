# X002 — results (seed 100, exploratory)

One model, run on 2026-12-16 on the local RTX 4060 Laptop (10,000 steps, about 1.5 hours). Plan and predictions:
`plan.md`. Numbers: `results/X002/` (`train-log.jsonl`; `modes.json`, every checkpoint in every mode;
`step-010000.json`, X001's probe; `bias/`, the bias measures on every checkpoint).

X002 keeps X001's residual read of the slots (content) and adds the bias, so its modes separate the two paths:
`nobias` = content only, `nocontent` = bias only, `off` = neither. `nocontent` was added after training, at the
user's request; it does not change the model. Re-evaluating the checkpoints with the final code reproduces the
logged losses of `on` and `nobias` at every step.

## Losses

| Step | on | off − on | other − on | nobias − on | nocontent − on |
|---:|---:|---:|---:|---:|---:|
| 1,000 | 1.8842 | +0.0106 | +0.0174 | +0.0004 | +0.0102 |
| 4,000 | 1.4575 | +0.0250 | +0.0446 | +0.0004 | +0.0244 |
| 7,000 | 1.3459 | +0.0309 | +0.0556 | +0.0004 | +0.0303 |
| 10,000 | 1.2949 | +0.0358 | +0.0588 | +0.0005 | +0.0351 |

X001 at step 10,000: 1.2951, with `off` − `on` = +0.0338. The bias is worth 0.0005 nats per token; the content
read, 0.035. The model is X001 with an unused extra.

By token class at step 10,000 (first story of 1,024 windows; `nobias` − `on`): first name mention +0.0004,
later name mention +0.0008, pronoun +0.0008, other +0.0004.

## λ and the bias

Final λ by block (4 heads each): (0.006, 0.057, 0.007, 0.091), (0.101, 0.042, 0.016, 0.034),
(−0.001, 0.012, −0.193, −0.021).

Mean share s (before λ) at step 10,000 from later name mentions, by block:

| Block | same name | other names | random, matched distance | all earlier (shift) |
|---|---:|---:|---:|---:|
| 1 | −0.364 | −0.345 | −0.231 | −0.225 |
| 2 | −0.050 | −0.094 | −0.128 | −0.207 |
| 3 | −0.279 | −0.264 | −0.166 | −0.094 |

Share by distance in block 1: −0.22 at 33–64 tokens, −0.28 at 65–128, −0.36 at 129–256, −0.37 at 257–511 (the
other blocks are alike). Change in the attention mass on earlier chunks due to the bias: at most 0.2 points per
head (largest: block 3, head 3, +0.19 points).

## Binding and write intensity

- Slot stability of characters 39.7% against 29.7% at random positions (X001: 37.7% against 31.7%).
- Reads: the slot most read when a known name comes next is one that wrote it 32.7% of the time, chance 22.3%
  (X001: 25.3% against 22.7%). This is the content read, not the bias.
- Transplant: B's names +0.19 nats, A's −0.18 (X001: +0.20 and −0.17).
- Write intensity before normalization (mean per token is 0.5 by construction), step 10,000: first name mention
  0.96, later mention 0.59, pronoun 0.36, other 0.48. At step 1,000: 1.37, 0.73, 0.37, 0.47. The slots read the
  first mention of a name about twice as much as an ordinary token, from early in training. X001, measured
  afterwards with the same script (`results/X001/write-intensity-step-*.json`): 1.09, 0.56, 0.40, 0.48 at step
  10,000 and 1.07, 0.68, 0.44, 0.46 at step 1,000. The preference for first mentions is already there without the
  bias; X002 only made it stronger early in training (1.37 against 1.07 at step 1,000).

## Predictions against results

| Prediction (plan.md) | Result | Held? |
|---|---|---|
| 1. At least one \|λ\| > 0.1 | −0.193 and 0.101 | Yes, barely |
| 2. Stability > 5 points above X001, gap to random doubled | +2.0 points; gap 10.0 against 6.0 (×1.7) | No |
| 3. If (2): `nobias` cost on later names and pronouns ≥ 1.5 × other | (2) failed; 0.0008 against 0.0004, at noise level | Not applicable |
| 4. Bias favours same name over other names and random | Only block 2 (−0.050 > −0.094 > −0.128), where λ ≈ 0.1 makes the difference ≈ 0.008 in the logits; blocks 1 and 3 rank same-name below random | No in effect |
| 5. Loss within 0.02 of X001 | 1.2949 against 1.2951 | Yes |

## Reading

- With a content path available, the bias is left nearly unused: λ stays small, the share differences between
  targets are a few hundredths, and the attention mass moves by less than a quarter of a point. The model does
  what X001 did.
- The share falls with distance, so whatever little the bias does with positive λ is a slight preference for
  nearer chunks; centring the share (as in X002-B) removes the room for that.
- Two things differ from X001 without the bias being used: reads find the slot that wrote a name more often
  (32.7% against 25.3%, chance about 22%), and binding is a little higher. With one seed per model these may be
  run-to-run variation.
