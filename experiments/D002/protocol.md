# D002 protocol: transfer to controlled language

**Status: design draft, 2026-12-14. Nothing is implemented.** D002 starts only after D000 is finished and evaluated (gate G0). Values marked *(pilot)* are guesses to be fixed before any official run.

## 1. Question

Can a dynamics module trained only on symbolic events help a model that reads sentences, while the module stays frozen? This is H3 of the project.

H3 is easy to confirm by accident, so it is split into three claims. Each one removes a different trivial explanation.

| Claim | Comparison | What it rules out |
|---|---|---|
| **C1, pretraining** | frozen pretrained POTATO > frozen random POTATO | Any extra recurrent circuit would help |
| **C2, structure** | frozen pretrained POTATO > frozen pretrained generic memory | Any memory trained on the same events would help |
| **C3, usefulness** | host with frozen POTATO > host trained on the same symbolic events itself | The extra data helps, and a module is not needed |

H3 as stated needs C1. The thesis of the project needs C1 and C2. A practical case needs all three.

"POTATO" here means the slot arm that D000 selects. If D000 does not separate POTATO-A from POTATO-B, the cheaper one is used.

## 2. Language

The text is generated from the D000 simulator, so every answer is exact.

> The key is in the red box. The red box is in the garage. Ana is in the garage. [...] Ana tries to pick up the red box. Ana goes to the kitchen. Where is the key?

**Attempts must be worded as attempts.** In W1 an action may fail silently. "Ana took the key" states that it worked, which would be false after a failure. All W1 actions except `MOVE` and `OBSERVE` therefore use forms such as "tries to" or "attempts to", with the same distribution for successes and failures. `MOVE` needs no such form, because a move to the current place leaves the same state. W0 text, where everything succeeds, may use plain past tense and is a secondary set.

**Entities.** Each story gives every entity a distinct name. A mention reaches the models as the random identifier `u_i` of D000 plus its type, at the position of the name. All arms get this, including the host alone. Finding out who "she" is belongs to D003.

**Wording.** Each event kind has about eight constructions *(pilot)*, which must vary the order of the arguments ("gives Bo the key", "gives the key to Bo"). Two per kind are held out for testing. Held-out constructions use only words and patterns that training shows with other kinds. Models trained from scratch cannot understand a verb they have never seen, so **unseen verbs are not tested here**. That needs a pretrained language model.

This is controlled language. A positive result says nothing about free text.

## 3. Data

| Set | Actions | Depth | Wording | Use |
|---|---|---|---|---|
| T-train, T-valid | 8 to 16 | **1 and 2 only**, for every entity at every time | training | Training and tuning |
| T-S0 | 8 to 16 | 1, 2 | training | In-distribution |
| **T-D3** | 8 to 16 | **3** | training | **Primary** |
| T-D3-wording | 8 to 16 | 3 | held out | Secondary |
| T-S5 | 8 to 16 | 4, 5, 6 | training | Secondary |
| T-S1 | 30, 100 | 1, 2 | training | Secondary |
| T-natural | 8 to 16 | 1 to 3 | training | Secondary, queries not calibrated |
| T-pairs | 8 to 16 | 1 to 3 | training | Interventions |

**Why depth 3 is primary.** The module saw depths 1 to 3 as symbols, while text training shows only 1 and 2. Success at depth 3 must therefore use something that the text did not teach. Depths 4 to 6 were seen by nobody, so they mix transfer with extrapolation, which D000 already studies.

**Why T-natural.** In the D000 pilot, POTATO-A scored 93% on calibrated S0 and 85% on uncalibrated S0, below a simple rule. All primary sets share the calibration, so this set checks that gains also hold on ordinary trajectories.

Text episodes use new random streams. None reuses a D000 trajectory. Training sizes are 2,000, 8,000, **32,000** (primary) and 128,000 stories *(pilot)*.

## 4. Models

### Reader: one sentence at a time

A small Transformer encodes **each sentence separately**. It cannot see other sentences, so it cannot track state. For each sentence it outputs *soft symbols*:

- `p(c)`, a distribution over the event and query kinds of D000;
- `a_k(i)`, for each role k, a distribution over the entities mentioned in the sentence, or none.

They replace the one-hot symbols in the equations of D000:

```
e_t = mix( gelu( Σ_c p(c) E[c] + Σ_k W_k Σ_i a_k(i) (u_i + τ_i) ) )
ρ_i = Σ_k a_k(i) r_k
```

The module and its tables `E`, `W` and `r` stay frozen; gradients pass through them to the reader. The same `Interface` class serves every D000 arm, so POTATO and the generic memories receive input of the same form.

This interface is strong help: it tells the reader that there are 13 kinds and three roles. It is not told which sentence means what. A free vector in place of `e_t` is tested as an ablation.

### What a module returns

Its final state (14 slots, or the per-event outputs or state of a generic memory) and its own answer vector `o` for the question. A small trainable cross-attention reads both and is the same in all arms. The pretrained decoder can thus be used, and a random module still has a trainable path.

### D002a: reader and module only

The answer comes only from the module, so the rest of the model cannot solve the task. This stage asks whether reading can be learned at all from final answers.

| Arm | Module |
|---|---|
| Symbols | pretrained, frozen, given the true symbols (ceiling, not a competitor) |
| Reader + POTATO | pretrained, frozen |
| Reader + POTATO random | random, frozen |
| Reader + generic | best generic arm of D000, pretrained, frozen |
| Reader + POTATO from scratch | random at the start, trained on text |

### D002b: a host that could do without the module

The host is a causal Transformer that reads the whole story (4 layers, about 3 M parameters *(pilot)*). At the question tokens, a gated cross-attention adds what the module returns. The gate starts at zero, so training begins from the host alone.

| Arm | Module | Role |
|---|---|---|
| Host | none | Baseline |
| Host-L | none; extra parameters equal to reader and module | Size control |
| Host-S | none; host first trained on the D000 symbolic training set, written with its own symbol tokens | **C3** |
| **Host + POTATO** | pretrained, frozen | **Main arm** |
| Host + POTATO random | random, frozen | **C1** |
| Host + generic | best generic arm of D000, pretrained, frozen | **C2** |
| Host + POTATO trainable | pretrained, trained further on text | Cost of freezing |

Host-S gets the same number of symbolic examples as the module. Compute cannot be matched as well, so FLOPs are reported for both phases.

**Training.** Cross-entropy on the final answer only. Optimizer and tuning rules follow D000, with equal tuning budget per arm, chosen on T-valid loss only. Modules come from the last checkpoints of the official D000 runs, never from the pilot and never chosen by result. Text seed *s* uses module seed *s*.

## 5. Gates

| Gate | Condition | If it fails |
|---|---|---|
| **G0** | D000 is evaluated, and a POTATO arm beats the best generic baseline on S5 | C2 has little chance. Stop, or rewrite D002 as a test of pretraining only |
| **G1, text** | Every story parses back to the exact events. Wording predicts success or failure no better than its base rate. A bag-of-words model and a question-only model score at most 35% on location. The D000 shortcut gates pass at the new depths | Fix the generator, not the limits |
| **G2, plumbing** | True symbols through the soft interface give the same answers as D000 code | Fix the code |
| **G3, reading** | Reader + POTATO is within 5 points of Symbols on T-S0 | Do not start D002b. See below |

If G3 fails, one diagnostic run adds a loss on the true symbols. If that works, the obstacle is learning to read from answers alone, not the dynamics. Any labelled version is reported as a different experiment.

## 6. Analysis

**Primary metric:** location accuracy on T-D3 with 32,000 stories, in D002b.

**Primary analysis:** paired difference per seed for C1, C2 and C3, with a 95% t interval. Five seeds *(pilot)*; the pilot prints only the standard deviation of the differences, as in D000. Host + POTATO must average at least 90% on T-S0; otherwise depth 3 is not interpretable.

| Outcome | Rule |
|---|---|
| **Claim supported** | Difference of at least 5 points, interval above 0 |
| **Claim rejected** | Upper end of the interval below 5 points |
| **Inconclusive** | Anything else |

| Pattern | Reading |
|---|---|
| C1, C2 and C3 | Pretrained entity dynamics transfers and is worth having as a module |
| C1 and C2, not C3 | It transfers, but giving the host the data works as well |
| C1 only | Pretraining matters, the POTATO structure does not |
| Not C1 | H3 is not supported in this setting |

Host and Host-L must also stay below Host + POTATO. If the host alone solves T-D3, the task is too easy to say anything.

**Secondary, Holm-corrected:** accuracy against number of stories, T-D3-wording, T-S5, T-S1, T-natural, and each query type. Accuracy is always split by whether the item ended where it started, since a model that repeats the initial state can look competent.

### Does the host actually use the module?

Higher accuracy is not proof. On T-pairs, the host text is kept and only the module changes:

1. **Swap.** Give the module the paired story, where one earlier event differs and the answer changes. Report how often the answer follows the module, the host text, or neither.
2. **Remove.** Close the gate, or replace the module state with that of an unrelated story.
3. **Stop.** Freeze the module state after event t. Only questions that depend on later events should suffer.

## 7. External check: the boxes task

[Kim and Schuster (2023)](https://arxiv.org/abs/2305.02363) describe seven boxes and up to 12 operations in text. It was not made by us, but it fits only partly:

- Operations have no agent ("Put the gift into Box 5") and do not fail. The frozen module never saw such events, so success without training is not expected.
- It asks for the full contents of a box, while our models name one entity. We would have to ask where an item is, and the scores would not be comparable with the published ones.
- There is no nesting, so it tests reading and persistence, not depth.
- The authors report that a fine-tuned T5 is almost perfect on the base split and degrades when wording overlaps little between training and test. The second split is the useful one.

It is therefore optional, after D002b, with the reader retrained. Check the licence in the repository first.

## 8. Cost

A planning guess; nothing has been measured. Freezing the module does not save much, because gradients still cross it to reach the reader.

| Item | Runs |
|---|---:|
| D002a: 4 trained arms, 3 seeds | 12 |
| D002b, primary size: 7 arms, 5 seeds | 35 |
| D002b, other three sizes: 4 arms, 3 seeds | 36 |
| **Total, without tuning** | **83** |

At 1 to 1.5 hours per run of 20,000 steps on the local GPU, that is 80 to 125 hours. The guess starts from the current pilot, where 1,000 steps of POTATO-B take about 180 seconds. Host-S adds its own pretraining. If the budget must shrink, cut the size curve first, then Host + POTATO trainable. C1, C2 and C3 are kept. D002a alone costs 12 to 18 hours and can stop the rest.

## 9. Limits and main risk

**The strongest argument against D002:** the soft symbols make the reader a small parser in front of a trained executor. Beating a random executor is then almost guaranteed, so C1 alone is weak evidence. C2 and C3 carry the weight, and the free-vector ablation shows how much the typed interface helps.

- The text world has exactly the rules on which the module was trained. Transfer to other rules is not tested.
- Entity links and types are given. In real text, finding them may be the harder half.
- PIGLeT already trained a dynamics model on simulator interactions and then joined it to a language model. D002 is a controlled test, not a new idea.

**Before freezing:** read PIGLeT and Kim and Schuster in full, and look for work on frozen modules joined to language models through gated cross-attention.

## 10. Where TinyStories fits

Not here. TinyStories has no record of where things are, and its next-word loss mostly measures grammar and vocabulary, so a better state tracker could leave it almost unchanged. How much tracking its stories need has not been measured.

In D003 it can supply the style: stories with pronouns, distractions and implied actions, plus inserted events and questions with known answers. A cheap first step is to sample some stories and count how many questions about them require tracking a change.

## 11. Decisions needed before implementation

1. Soft symbols as the main interface, with the free vector as an ablation. Recommended, because a failure is easier to locate.
2. Depth 3, hidden from the text, as the primary test. Recommended over depths 4 to 6.
3. Names linked to entities for all arms. Recommended; learned links move to D003.
