# X002 — slots that steer the Transformer's attention

Status: exploratory, out of the D000 protocol, like X001. One model, one seed. The reference is X001
(`experiments/X001-tinystories/`), trained with the same seed, data order and settings.

## Question

In X001 the slots only add to the token states, and they did not come to stand for characters. If the slots
also decide where the upper blocks look, does that give the memory a reason to hold one entity per slot?

## Model (`biased.py`, POTATO-B-LM-bias)

X001's model, unchanged, plus a bias on the self-attention of the three upper blocks:

- Write affinity of token j: how much each slot read j when its chunk was written (X001's write attention,
  averaged over heads), normalized over the slots.
- Read affinity of token i, in each upper block: attention of i over the slots as they were after the previous
  chunk (a projection of its own, per block).
- Bias for i looking at j: λ_h · log(N · Σ_k read_i(k) · write_j(k)), with N = 16 slots, one λ per head and
  block, starting at 0. The log is 0 when the affinities carry no information (uniform), positive when i and j
  share slots.
- Only for j in an earlier chunk than i: the write affinity of the current chunk depends on tokens later in the
  chunk, so using it would leak the future. Within a chunk the bias is 0.

Training as X001 (about 1.5 hours on the RTX 4060 Laptop, against 1 hour for X001): AdamW (0.9, 0.95), lr 1e-3, 500 warm-up steps, cosine to 1e-4, weight decay 0.1, batch 64,
10,000 steps, bf16, seed 100, a checkpoint every 1,000 steps.

## Measures

Every 500 steps on X001's 1,024 validation windows: loss with the memory on, off (no reads and no bias),
`other` (another story's memory), `nobias` (reads on, bias off); the λ of every head.

At step 10,000, with X001's probe (`probe.py`, same windows):
1. loss by token class under each mode;
2. binding: stability of a character's slot against random positions, and read hits, as in X001;
3. the bias itself: mean bias from a later mention of a name to earlier mentions of the same name, to earlier
   mentions of other names, and to random earlier tokens at the same distance.

## Predictions, written before training

1. At least one head ends with |λ| > 0.1. If not, the bias went unused and the rest is moot.
2. Binding rises above X001: stability of a character's slot more than 5 points above X001's 37.7%, with X001's
   gap to the random-position baseline (6 points) at least doubled. I put this at even odds.
3. If (2) holds, turning the bias off (`nobias` − `on`) costs at least 1.5 times more per token on later name
   mentions and pronouns than on other tokens. In X001 the cost of `off` was spread evenly.
4. The bias favours earlier mentions of the same name over other names and over random tokens at the same
   distance; if it favours near tokens over far ones as much, it has become a recency prior instead.
5. Total validation loss at step 10,000 within 0.02 nats of X001's 1.295, either way.
