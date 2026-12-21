# Prior art

Scope: a first pass made on 2026-12-13, enough to design D000 but not enough to support a novelty claim. The **Read** column shows how far each source was checked: *text* means the main text was read (possibly without appendices), *abstract* means only the abstract or search excerpts.

## Closest work

| Work | What it already provides | Read |
|---|---|---|
| [Recurrent Entity Networks](https://arxiv.org/abs/1612.03969) (Henaff et al., 2017) | Gated entity slots with shared update parameters, trained from answers. The paper states that there is "no direct interaction between the memory cells". Trained on lengths 1 to 20 in a two-agent grid world, its error was 0 at length 40 and 0.08 at length 80 | text |
| [RelNet](https://arxiv.org/abs/1706.07179) (Bansal et al., 2017) | Adds a memory for every entity pair, trained from answers. Relations are written at every step but never feed the entity update; they are read at query time. bAbI mean error 0.3%, against 0.5% for EntNet | text |
| [Relational recurrent networks](https://arxiv.org/abs/1806.01822) (Santoro et al., 2018) | Memory slots that interact through attention at each recurrent step | abstract |
| [Neural Process Networks](https://arxiv.org/abs/1711.05313) (Bosselut et al., 2018) | Actions as learned operators applied to entity states | abstract |
| [Neural Production Systems](https://arxiv.org/abs/2103.01937) (2021) | Shared rules applied sparsely to the slots involved; reports extrapolation from few to more objects | abstract |
| [Recurrent Independent Mechanisms](https://arxiv.org/abs/1909.10893) | Recurrent modules that communicate sparsely through attention | abstract |

## Relational dynamics and world models

| Work | Relevance | Read |
|---|---|---|
| [Interaction Networks](https://arxiv.org/abs/1612.00222) (Battaglia et al., 2016) | Pairwise effects aggregated per object to predict physical dynamics | abstract |
| [Graph Networks](https://arxiv.org/abs/1806.01261) (Battaglia et al., 2018) | General framework that covers POTATO-B's message passing | abstract |
| [C-SWM](https://arxiv.org/abs/1911.12247) (Kipf et al., 2020) | Action-conditioned graph network transition over object slots, with a contrastive loss | abstract |
| [HOWM](https://arxiv.org/abs/2204.13661) (2022) | Compositional generalization in object-oriented world models | abstract |
| [PIGLeT](https://arxiv.org/abs/2106.00188) (Zellers et al., 2021) | Dynamics model learned from 280k simulator interactions, then used by a language model. The closest precedent for H3 | abstract |
| [Pointer Graph Networks](https://arxiv.org/abs/2006.06380) (Veličković et al., 2020) | Learned pointers for dynamic connectivity, tested on 5x larger inputs. Our containment forest is a close relative. Its pointers are supervised, ours are not | abstract |

## State tracking and systematic generalization

| Work | Relevance | Read |
|---|---|---|
| [The Illusion of State in State-Space Models](https://arxiv.org/abs/2404.08819) (Merrill et al., 2024) | Fixed-depth transformers and linear state-space models are limited on permutation composition; in their experiments simple RNNs learned it | abstract |
| [On the "Induction Bias" in Sequence Models](https://arxiv.org/abs/2602.18333) (Ebrahimi et al., 2026) | Transformers need far more data than RNNs as length and state space grow. With answers only, their transformer learned parity at length 10 but not at 20 | partial text |
| [(How) Do Language Models Track State?](https://arxiv.org/abs/2503.02854) (Li et al., 2025) | Language models learn associative shortcuts; the authors found no evidence of step-by-step simulation | abstract |
| [Entity Tracking in Language Models](https://arxiv.org/abs/2305.02363) (Kim and Schuster, 2023) | The boxes task: seven boxes, up to 12 operations in text. A fine-tuned T5 was near-perfect on the base split and degraded when wording overlapped little. Optional external check in D002 | partial text |
| [CLUTRR](https://arxiv.org/abs/1908.06177) (Sinha et al., 2019) | Tests longer relational chains than those in training | abstract |
| [Edge Transformers](https://arxiv.org/abs/2112.00578) (Bergen et al., 2021) | Stronger systematic generalization from explicit pair states | abstract |
| [Randomized Positional Encodings](https://arxiv.org/abs/2305.16843) (Ruoss et al., 2023) | Remedy for positions unseen in training; used in our Transformer baseline | abstract |

## What exists and what is open

Every component of POTATO-B exists: entity slots, shared gated updates, action operators, message passing, and slot interaction inside a recurrence. **POTATO-B should not be presented as a new architecture.**

Three aspects may still be informative. None was found in this pass, which is weak evidence that they are missing from the literature:

1. An isolated comparison of receiver-specific messages and a shared multi-round read, with parameters, write rule and decoder held equal.
2. A separation of *when* relations are computed (during updates or at the query), by crossing the interaction type with the decoder strength.
3. Attempts that may fail silently, which remove precondition leakage and make updates depend on derived relations.

## Before publishing anything

- Read in full the works marked *abstract* in the first table, above all relational recurrent networks and Neural Production Systems, since POTATO-B is close to both.
- Search for later work that cites RelNet and EntNet, and for silent action failure in text-world and planning benchmarks.
- Review recent work on looped transformers for state tracking, which the search surfaced but which has not been read.
