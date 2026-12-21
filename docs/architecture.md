# Architecture

## Names

Every architecture designed in this project has a name starting with POTATO. Generic baselines keep their usual names, since they are not ours.

| Name | What it is | Name in `projeto.md` |
|---|---|---|
| **POTATO-A** | Entity memory: one shared workspace per event | A3 |
| **POTATO-B** | Entity dynamics: one workspace per entity | A4 |
| **POTATO-C** | Control with the compute of POTATO-B, but workspaces not bound to entities | none |
| **POTATO-A1**, **POTATO-B1** | POTATO-A and POTATO-B with a decoder that reads memory only once | none |
| **POTATO-A-U1** | POTATO-A with only 1 read round during each event update (`rounds=1`) | none |
| Transformer, GRU, Transformer+GRU | Generic baselines | A0, A1, A2 |
| Transformer-L | Larger Transformer | none |

## Shared inputs and outputs

All models receive the same event stream: the initial facts in random order, then the actions, then one query.

- **Entities.** Entity *i* has an identifier vector `u_i` in R^64, drawn from a Gaussian and normalized to unit length, new in every episode. Its type embedding `τ` is added wherever `u_i` enters an event. There is no table of global entities, so nothing is tied to a fixed identity.
- **Events.** An event has a kind κ (initial fact, action or query) and up to three arguments `p_1..p_3`:

  `e_t = MLP_e(E[κ_t] + Σ_k W_k (u_{p_k} + τ_{p_k}))`

- **Answers.** Each model produces a vector `o`. The score of entity *i* is `oᵀ W_u u_i`, plus a learned `NONE` option. The loss is cross-entropy on the final answer.

## POTATO-A and POTATO-B: one equation, one difference

Each entity has a slot `h_i` in R^d, starting at `h_i = W_0 (u_i + τ_i)`. `ρ_i` is the sum of learned role vectors for the arguments that entity *i* fills in the current event, or zero if it is not mentioned. All parameters are shared across slots, time steps and rounds.

**POTATO-A, entity memory.** One workspace `z` per event reads the memory for K rounds, and every slot then receives the same `z`:

```
z⁰   = MLP_z(e_t, 0, 0, 0)
αʳ_j = softmax_j( (W_q zʳ⁻¹)ᵀ W_k[h_j; u_j] / √d )
zʳ   = GRU( Σ_j αʳ_j (W_v[h_j; u_j] + W_z zʳ⁻¹), zʳ⁻¹ )        r = 1..K
z_i  = zᴷ   for every i
```

**POTATO-B, entity dynamics.** Each entity *i* has its own workspace and its own attention over the others:

```
z_i⁰  = MLP_z(e_t, ρ_i, h_i, u_i)
αʳ_ij = softmax_j( (W_q z_iʳ⁻¹)ᵀ W_k[h_j; u_j] / √d )
z_iʳ  = GRU( Σ_j αʳ_ij (W_v[h_j; u_j] + W_z z_jʳ⁻¹), z_iʳ⁻¹ )  r = 1..K
```

**Same write for both:**

```
g_i  = σ( W_g [h_i; u_i; ρ_i; z_i] )
h_i ← LayerNorm( h_i + g_i ⊙ tanh( W_h [h_i; u_i; ρ_i; z_i] ) )
```

Attention is multi-head; one head is shown.

### What the difference means

| | POTATO-A | POTATO-B |
|---|---|---|
| Question asked of memory | "What does this event need to know?" | "What do *I* need to know, given this event?" |
| Workspaces per event | 1 | N, one per entity |
| Entities exchange messages during an update | No, they only share a broadcast | Yes, through `z_j` |
| Parameters | identical | identical |
| Update cost | O(K·N) | O(K·N²) |
| Equivariant to slot order | Yes | Yes |

Both models are permutation equivariant, so equivariance cannot explain a difference between them. Neither contains a rule about containment, validity or location.

**Both can express a correct solution.** POTATO-A can store direct parents and follow them from the event's arguments, one hop per round. POTATO-B can do the same, or keep derived locations up to date. With K = 8 and at most 6 hops, rounds do not limit either one. These are arguments about expressiveness; whether training finds such solutions is the empirical question.

In POTATO-C, each unbound workspace adds its own message `W_z z` where POTATO-B adds the messages of the other entities. Its learned code takes the place of `ρ_i` in `z⁰`.

### Query decoder

The decoder is the POTATO-A read loop with its own parameters, started from the query event. It returns `o = MLP(z)`. It has a single workspace in all arms, so POTATO-B gets no pairwise decoder.

- **R** (relational): K rounds, able to follow parent chains at query time.
- **S** (simple): one round.

### Arms

| Arm | Update | Decoder | Purpose |
|---|---|---|---|
| **POTATO-B** | workspace per entity | R | **Primary arm** |
| **POTATO-A** | shared workspace | R | Secondary: the cheaper slot model |
| POTATO-A1, POTATO-B1 | as above | S | Is relational work done during updates or at the query? |
| POTATO-A-U1 | shared workspace, 1 update round | R | Does POTATO-A rely on multi-round reads during updates? |
| POTATO-C | N workspaces with learned codes, not bound to entities; slots receive their mean | R | **Primary control**: same compute as POTATO-B |

## Generic baselines

- **Transformer.** Causal, pre-norm, with rotary positions drawn at random from a longer range during training so that long test sequences stay within the trained range. **Transformer-L** is a larger version, for the accuracy-versus-compute curve.
- **GRU.** Two layers over `e_t`.
- **Transformer+GRU.** Causal Transformer layers with one residual GRU layer in the middle.
- **Symbolic oracle.** The simulator itself, as a correctness reference only.

In every arm, the queries of a trajectory are answered independently: no query can see another one. Tests check this, together with padding, slot order and the equal parameters of POTATO-A and POTATO-B.

The three baselines get the same information in `e_t`, but have no per-entity slots.

## Estimated cost

Computed by `experiments/D000/estimate_costs.py`. These are analytic planning numbers, not measurements. MACs are for one forward pass of one example with 14 entities and 10 initial facts.

| Arm | Parameters | MACs, 8 actions | MACs, 300 actions |
|---|---:|---:|---:|
| Transformer (d=120, 6 layers) | 1.10 M | 20 M | 392 M |
| Transformer-L (d=384, 8 layers) | 14.58 M | 270 M | 4,700 M |
| GRU (d=280, 2 layers) | 1.18 M | 18 M | 293 M |
| Transformer+GRU (d=120, 5 layers + GRU) | 1.02 M | 18 M | 354 M |
| POTATO-A-U1 (d=160) | 1.03 M | 71 M | 1,177 M |
| POTATO-A1 / POTATO-A (d=160) | 1.03 M | 99 M / 101 M | 1,685 M / 1,687 M |
| POTATO-C (d=160) | 1.03 M | 567 M | 9,713 M |
| POTATO-B1 / POTATO-B (d=160) | 1.03 M | 565 M / 567 M | 9,712 M / 9,713 M |

**At equal parameters, POTATO-B costs about 5.6 times as much as POTATO-A and about 25 to 30 times as much as the generic baselines.** H4 (efficiency) therefore starts at a disadvantage in this dense form. Sparse updates could reduce the gap, but they are a later experiment, worth building only if dense POTATO-B shows a benefit.

The persistent state is 14 × 160 = 2,240 numbers for POTATO-A and POTATO-B and 560 for the GRU. The Transformer has no fixed-size state: its cache grows with the sequence.
