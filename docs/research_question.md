# Research question

## The claim D000 tests

> Given the same inputs, parameters, write rule and query decoder, does letting **each entity gather its own information from other entities while the state is being updated** improve generalization to relational depths never seen in training, compared with **one shared, event-centred read of memory**?

The first option is POTATO-B (entity dynamics) and the second is POTATO-A (entity memory). [architecture.md](architecture.md) gives the equations.

Since 2026-12-14 this comparison is secondary. The primary one asks whether POTATO-B beats both the best generic baseline and POTATO-C, which has the same compute without binding workspaces to entities. The [protocol](../experiments/D000/protocol.md) gives the reasons and the rules.

D000 covers one part of H1 (deeper relations as the primary outcome, longer sequences as a secondary one). All models are trained only on final answers, so D000 also gives preliminary evidence on H2. It says nothing about H3, and nothing about unseen action combinations or entity counts.

## Critical evaluation of the hypothesis

**1. A simple algorithm solves the world without entity-to-entity messages.** Store only each entity's direct parent (its holder, container or location). `MOVE(agent, garden)` then changes one entry, even if the agent carries ten nested boxes. The location of a key is found at query time by following parents. We call this the *lazy* strategy. The alternative, *eager*, pushes the new location to every carried entity at each move. Eager updating costs more and is not needed for correctness.

**2. If every action in the data is valid, update-time reasoning is almost unnecessary.** Under the lazy strategy, only `DROP` needs another entity's state: the object lands where the agent is. An experiment on such data could not say much about dynamics.

**3. Valid-only data also leaks the state.** A valid `TAKE(agent, key)` reveals that the agent and the key are in the same place. A model could answer from such hints without tracking anything.

Points 2 and 3 have the same remedy. In the main world, W1, the sequence contains *attempts*. An attempt whose preconditions fail changes nothing, and the model is not told that it failed. Deciding whether `INSERT` succeeds requires the effective locations of the agent and the container at that moment, which can be several hops away. Relational computation during the update is therefore needed, and an action no longer proves its own preconditions. A second world, W0, has valid actions only and serves as a mechanism control.

**4. POTATO-A could be made to lose by construction.** In the published Recurrent Entity Network, memory cells do not interact during updates. Such a model cannot resolve `DROP` or failed attempts, so beating it would show only that missing information is missing. Our POTATO-A can read the whole memory for several rounds before writing, which is enough to follow parent chains. POTATO-A is therefore expressive enough to solve W1 exactly, and any POTATO-B advantage must come from learning and generalization.

## What would count as a dynamics model

High accuracy alone does not separate the abilities listed in the brief. D000 uses these behavioural criteria:

| Ability | Evidence required |
|---|---|
| Memorizing sequences | Ruled out by fresh identifiers in every episode and held-out seeds |
| Retrieving observed facts | Baselines that use only the last mention or the initial state must score low |
| Tracking current state | Correct direct-holder and direct-container answers after changes |
| Action-conditioned transitions | Correct on both members of a pair that differs in one event, including success turned into failure |
| Reusing transitions | Accuracy at 4 to 6 hops after training at 3 hops or fewer |
| Autonomous prediction | Not tested separately: D000 has no rollout regime (S8) |

## Trivial solutions and dataset shortcuts

| Shortcut | Countermeasure | Check |
|---|---|---|
| Identifier reveals type or role | Random identifier vector per entity and episode; slots and facts shuffled | Permutation test |
| Action validity reveals state | Failed attempts in W1; `OBSERVE` has no precondition | Classifier that sees one event and predicts success |
| All attempts assumed successful | Half of the attempts drawn to fail, by a single broken precondition | Symbolic solver that ignores failures |
| Most items never move | Main query chosen so that shortcuts score near chance | Solver that follows only `MOVE` |
| Answer frequency | Locations are interchangeable: slots are shuffled in every episode | Frequency of the most common answer slot |
| Last or first location mentioned | Pairs where the relevant event sits at varied positions | Last-mention, last-move and initial-location heuristics |
| Length or padding | Length drawn independently of depth; masked padding | Correlation between length and depth |
| Shallow reasoning is enough at depth | Report against a solver cut at 3 hops | Depth-truncated solver |
| Deep test data looks different in other ways | Ask shallow queries on the same deep trajectories | Matched shallow-query control |

## Architectural confounders

| Confounder | Control |
|---|---|
| POTATO-B has more compute, at equal parameters | POTATO-C: the same compute as POTATO-B, with workspaces not bound to entities |
| A stronger query decoder explains the gain | The same decoder in both, in two strengths (one read, or K reads) |
| Depth limited by the number of rounds | K = 8 weight-tied rounds for both, above the maximum of 6 hops |
| Slot models are told which slot an event mentions | Identical for POTATO-A and POTATO-B. It does confound comparisons with the generic baselines, which must be reported as "slot structure plus interaction" |
| More entities at greater depth | Entity count and composition fixed across all regimes |
| Longer sequences at greater depth | Depth test keeps the training lengths |
| Unequal tuning | Same number of tuning runs per arm, selected on in-distribution validation only |

## What D000 cannot show

A positive result would support one inductive bias in one synthetic world. It would not show physical understanding, usefulness for language models or architectural novelty. A negative result would not refute every form of relational dynamics, only this formulation at this scale under final-answer supervision.
