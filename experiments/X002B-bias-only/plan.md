# X002-B — slots that reach the Transformer only by steering its attention

Status: exploratory, out of the D000 protocol, like X001 and X002. One model, seed 100. Authorized on
2026-12-16, to start after X002 ends. Registered before X002's final results and before any X002-B run.

## Question

If POTATO's memory can reach the Transformer only by modulating its attention, with no content added to the
token states, does it take on a different function from X001 and X002, where it also adds content?

## Model (`../X002-slot-attention-bias/biased.py`, arch `b-lm-bias-only`)

X002's model with three changes and nothing else:

1. **No residual read.** The `CrossRead` modules are removed entirely: the slots add nothing to the token
   states. (They are built and then deleted, so every other initial weight equals X002's.) The memory reaches the
   Transformer only through the bias, and the bias is the only path by which the loss trains the memory.
2. **λ starts at magnitude 0.1 with balanced signs**: +0.1, −0.1, +0.1, −0.1 for the four heads of each upper
   block. With λ = 0 the memory would get no gradient at first (∂L/∂write = λ · …), though λ itself could still
   learn; a non-zero start avoids depending on that. Balanced signs avoid choosing in advance between attending
   to shared slots and avoiding them.
3. **The share is centred per query over the earlier chunks**:
   s̃(i, j) = s(i, j) − mean over earlier-chunk j' of s(i, j'), for j in an earlier chunk; 0 within i's chunk.
   Without centring, a share that is negative on average would let λ act as a shift between the current chunk
   and the past (a recency or anti-recency prior) instead of a choice among past tokens. A mean of zero in the
   logits does not keep the attention mass after the softmax, so that mass is monitored (below).

Kept from X002: the formula s(i, j) = log(N · Σ_k read_i(k) · write_j(k) + 10⁻⁴), N = 16; the bias only for j in
an earlier chunk; the normalization of the affinities (write attention averaged over heads, then normalized
over the slots for each token; read affinity a softmax over the slots); the causal mask applied after the
multiplication by λ, so it holds whatever λ's sign (`bias()`; checked with λ = ±2, ±3).

Training as X001 and X002: same data, data order, seed 100, AdamW (0.9, 0.95), lr 1e-3, 500 warm-up steps,
cosine to 1e-4, weight decay 0.1, batch 64, 10,000 steps, bf16, a checkpoint every 1,000 steps. 6.77M parameters.

## Measures

- Every 500 steps on the 1,024 validation windows: loss `on`, `off` (no bias: the plain Transformer the model
  contains) and `other` (another story's memory); the 12 λ.
- On every checkpoint, afterwards (`bias_probe.py`):
  - attention mass that each upper head puts on earlier chunks, with the bias and with the causal mask only,
    from the same inputs;
  - the distribution of write intensities before normalization (Σ_k of the head-averaged write attention per
    token; its mean is 0.5 by construction), by token class;
  - the share from later name mentions to earlier mentions of the same name, of other names, and to random
    non-name tokens at a matched distance, and the share by distance.
- At step 10,000, X001's probe: loss by token class under each mode, binding of slots to characters.

The same bias measures are run on X002, with X002's modes `nobias` (content only) and `nocontent` (bias only).

## Predictions, written before training

1. The bias stays in use: at step 10,000 at least one head per block has |λ| > 0.1.
2. Removing the bias costs more than in X002: `off` − `on` ≥ 0.005 nats per token (X002 at step 4,000:
   `nobias` − `on` = 0.0004).
3. Total loss `on` is worse than X001's 1.295 by 0.005 to 0.03 nats: the memory's content no longer reaches the
   tokens.
4. The cost of `off` falls on later name mentions and pronouns: at least 1.5 times the cost on other tokens.
5. The share favours earlier mentions of the same name over other names and over random tokens at a matched
   distance, in at least one block.
6. Binding: the gap between a character's slot stability and the random-position baseline is larger than X001's
   (6 points). Even odds.
7. The bias moves the attention mass on earlier chunks by less than 5 points averaged over heads; individual heads
   may move more, in the direction of their λ's sign.

The hypothesis of a different specialization is supported if (2), (4) and (5) hold together; (6) and (7) say
how it is organized.
