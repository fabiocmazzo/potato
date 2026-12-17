# X002-B — results (seed 100, exploratory)

Bias-only variant of X002: no residual read of the slots, λ starting at ±0.1 with balanced signs, the bias centred
per query over earlier chunks. Plan and predictions, registered before training: `plan.md`. Data in
`results/X002B/` (`train-log.jsonl`, `config.json`, `modes.json`; `step-010000.json`, X001's probe; `bias/`, the
bias measures on every checkpoint). Training as X001 and X002 (seed 100, 10,000 steps, about 64k tokens/s at the
end). Exploratory: nothing here selects checkpoints or changes the official protocol.

## Losses

Validation, 16 batches of 64 windows, same batches for every mode:

| Step | `on` | `off` − `on` | `other` − `on` |
|---:|---:|---:|---:|
| 1,000 | 1.9030 | +0.0008 | +0.0014 |
| 5,000 | 1.4153 | +0.0004 | +0.0010 |
| 10,000 | 1.2975 | +0.0006 | +0.0015 |

X001 at step 10,000: 1.2951 (`off` − `on` = +0.0338). X002: 1.2949 (`nocontent` − `on` = +0.0351, `nobias` − `on` =
+0.0005). Without the content path the memory is worth well under a thousandth of a nat per token at every
checkpoint, and the model is 0.0024 nats worse than X001: nearly a plain Transformer.

Cost of `off` by class at step 10,000 (1024 windows): first name mention −0.0015, later mention +0.0105, pronoun
−0.0011, other +0.0005. The only class that uses the bias at all is later mentions of a name (`other`: +0.0124).

## λ and the bias

λ at step 10,000 (block × head): (−0.004, −0.022, −0.002, −0.103), (0.047, 0.023, 0.011, 0.024),
(0.011, 0.002, 0.119, 0.010). Most heads drifted from ±0.1 towards zero; one head in block 1 kept a negative λ and
one in block 3 a positive one. The balanced signs did not survive.

Share s (centred, so its mean over earlier chunks is 0 by construction) at step 10,000, for the key token at the
previous mention of the same name, at another name, and at a random token at matched distance:

| Block | same | other names | random |
|---:|---:|---:|---:|
| 1 | +0.106 | +0.296 | −0.029 |
| 2 | −0.102 | −0.256 | +0.026 |
| 3 | −0.862 | −1.114 | +0.139 |

The share separates names from other tokens (up in block 1, down in blocks 2 and 3), but not the same character from
another one. By distance it rises from about −0.05 (33–64 tokens) to +0.14 (257–511): after centring it no longer
acts as a recency prior.

Attention mass on earlier chunks moves by at most 0.4 points per head (block 3, head 3: 77.3% against 76.9%
with the causal mask only).

## Binding and write intensity

- Slot stability of characters 40.3% against 29.2% at random positions (X001: 37.7% against 31.7%; X002: 39.7%
  against 29.7%). No reads to measure hits on.
- Transplant: no effect (log-probability changes below 0.002 nats).
- Write intensity before normalization, step 10,000: first name mention 1.89, later mention 0.52, pronoun 0.32,
  other 0.50 (X001: 1.09, 0.56, 0.40, 0.48). At step 1,000: 0.58, 0.88, 0.47, 0.48. The slots end up reading first
  mentions almost four times as much as an ordinary token, the strongest preference of the three runs, even though
  the model hardly uses what they hold.

## Predictions against results

| Prediction | Result | Held |
|---|---|---|
| 1. A head with \|λ\| > 0.1 in every block | Block 2 peaks at 0.047 | No |
| 2. `off` − `on` ≥ 0.005 | +0.0006 | No |
| 3. `on` worse than X001 by 0.005–0.03 | 0.0024 worse | No (below the range) |
| 4. `off` cost on later names and pronouns ≥ 1.5 × other | Later names +0.0105, pronouns −0.0011, other +0.0005; pooled 0.0030 (×6) | Yes, at a scale that does not matter |
| 5. Share favours the same name over other names and random in a block | No block does both | No |
| 6. Binding gap larger than X001's 6 points | 11.1 points | Yes |
| 7. Earlier-chunk mass moves < 5 points | ≤ 0.4 points | Yes |

The hypothesis needed (2), (4) and (5); (2) and (5) failed, so it is not supported.

## Reading

Restricting POTATO to modulating attention did not produce a different functional specialization; it produced
almost no function. The slots still organize themselves around characters (stable binding, heavy writes on first
mentions), but the bias they build distinguishes "name" from "not name", which the Transformer's own attention
already does, and not one character from another. The only measurable use, later name mentions, is a
hundredth of what the content path gave in X001. With one seed and one bias form, this says that a log-affinity
bias of this kind is a weak channel, not that attention modulation in general is.
