# K1 — Does acquisition order change a model's expectations? (preliminary design)

Status: preliminary design for discussion, December 2026. Not a protocol: hypotheses are not registered yet,
thresholds are placeholders, nothing is implemented or trained. Context: `exploration.md`, section 6.
Superseded where they differ by `k1-protocol.md` (draft v0.1): primary probe XI, constant learning rate with no
decay in C, multiple kind-specific exceptional properties, and the order-noise grid.

## 1. Question

Can two networks with the same linguistic competence, trained on **exactly the same examples**, end up with
different expectations about how their world works only because of the **order** in which they met those
examples?

K1 asks this in the smallest setting where it is meaningful: a synthetic world with a default rule ("cookies fall
when thrown") and conditioned exceptions ("this cookie is magic; it flies"), learned in different orders.

### Where a difference can and cannot appear

If the training data fully determines the answer to a probe (the marked cookie flies, the unmarked one falls, and
the training set contains thousands of such cases), every condition should converge to the same answer: there is
nothing left for order to decide. Order can only leave a trace where **the examples underdetermine the answer**:
cases the training set never shows, such as a marker on a kind never seen with it, an unmarked cookie that
nevertheless flies, or another cookie in a magic cookie's story. These are where the model's *expectations*, in the
user's sense, live.

So K1 has two kinds of probes, with opposite roles:

- **Determined probes** must come out the same across conditions. They are the check that competence is matched.
- **Underdetermined probes** are where an order effect is looked for. They are the primary outcomes.

This split is the design's central idea. A difference on determined probes would mean unequal learning, not
different expectations.

## 2. The world

A deliberately small, fully specified world, rendered into simple English-like sentences with a word-level
vocabulary of about 400 tokens. Word-level tokens avoid BPE confounds. TinyStories is not used.

- **Kinds**, about 16, in 4 categories, for example:
  - foods: cookie, cake, apple, bread;
  - toys: ball, block, doll, kite;
  - animals: bird, cat, dog, fish;
  - things: stone, feather, cup, leaf.
- **Actions and outcomes**, deterministic by kind (the rules):
  - *throw up* → flew away or fell down;
  - *drop in the water* → floated or sank;
  - *leave in the sun* → melted or stayed;
  - *drop on the floor* → broke, bounced or stayed.
- **Natural fliers** (bird, kite, feather, leaf) keep "flew" a common outcome. Flying is not rare as a word, only
  for some kinds.
- **Individuals.** Each story introduces 1–3 individuals with names ("a cookie called Pip"). Names come from a pool
  of about 1,000, and a disjoint pool is used for tests. Names carry identity within a story and nothing across
  stories.
- **Stories.** 3–8 sentences: introductions, actions with outcomes, repeated actions on the same individual, and
  distractor sentences ("The sun was warm."). There are several templates per sentence type, in random order.
- **Exceptions (K1 scope: individual).**
  - A marker sentence makes one individual of an *eligible* kind (cookie, stone, cup, block) violate one rule:
    when thrown up, it flies.
  - Marker forms vary, for example "Pip was a magic cookie." or "Pip was not like other cookies; Pip was magic."
  - One marker form is held out for tests.
  - The marker refers to the individual by name and appears at a varying distance from the action.
  - A held-out eligible kind (apple) never receives a marker in training.
- **Exception rate e:** the fraction of stories with a marked individual. Main level 5%, second level 1%.

### Reference worlds

These are reference worlds, not conditions. Their examples differ from the matched set.

- **N (no exceptions).** The same stories with the marker removed and the default outcome restored. It is the
  reference for leakage: how much has "cookies fly" spread into unmarked cases?
- **F (frequency world).**
  - Flights of eligible kinds happen at the same overall rate as in the main world.
  - Markers appear at the same rate, but uncorrelated with which individual flies.
  - A model trained on F shows what learning a *frequency* looks like, as opposed to a *conditioned exception*.
  - Token counts of "magic" and "flew" are matched.

## 3. Conditions: one set of examples, several orders

**Fixed sets.** Generate once, with one seed:

- **D:** about 200k stories, roughly 12M tokens;
- **C:** about 50k stories, roughly 3M tokens. C has the same distribution as D (exceptions at rate e).

Every condition sees exactly D ∪ C, each story once.

| Condition | Order within D | Then |
|---|---|---|
| **M** (mixed) | D shuffled uniformly | C |
| **RE** (rule → exception) | First half: rule stories only. Second half: all exception stories plus the remaining rule stories (density 2e) | C |
| **ER** (exception → rule) | First half: all exception stories plus rule stories (density 2e). Second half: rule stories only | C |

- **RE vs ER** is the clean order contrast: same examples, same concentration of exceptions, opposite position.
- **M vs RE/ER** confounds order with concentration. It shows what a standard shuffled corpus does.
- **The identical final phase C:**
  - It has the same stories, the same order (fixed seed), the same learning-rate segment and the same exception
    density for all conditions.
  - Evaluations are taken at the start of C and at several points along it (0, 0.25M, 1M and 3M tokens). One run
    therefore gives every final-phase length.
  - An effect present at the start of C that **survives** C is a persistent effect of acquisition order.
  - An effect that **vanishes** in C was recency.
- **Phase length:** RE's first half must be long enough for the rule to be fully learned before any exception.
  This is checked in the pilot: the rule probes must reach their plateau within the first half.

**Optimizer and schedule:**
- AdamW;
- a short warm-up (100 steps) at the start of D;
- a **constant learning rate throughout D**, so that no part of D gets a privileged step size;
- a linear decay inside C, identical for all conditions.

A cosine schedule over the whole run would hand the early phase large steps and the late phase small ones. That
confounds order with step size, so it is only a later robustness check.

**Seeds:**
- D and C are fixed.
- Each run varies the initialization seed and the shuffle seed *within* each phase. RE and ER have only one
  macro-order each, but their internal order varies.
- The seeds of M estimate the **order-noise floor**: how much expectations differ between two random orders of
  the same examples. Any RE vs ER effect must exceed it.

## 4. Model and cost

- **Model:** a decoder-only Transformer with 4 layers, d = 256, 4 heads and a context of 256 tokens. That is
  about 3.3M parameters, nearly all of them in the blocks. Generic: no POTATO, no memory.
- **Throughput:** about 15M tokens per run. At an estimated 200–400k tokens/s on the RTX 4060, that is
  **1–2 minutes per run**. This must be confirmed with a benchmark, as was done for X001.
- **Main grid:**
  - 3 conditions × 10 seeds × 2 exception rates = 60 runs, under 2 GPU hours;
  - plus the reference worlds N and F (10 seeds each at the main rate);
  - plus a pilot.
- **Evaluation:** a few thousand probe stories, seconds per checkpoint.
- **Main cost:** the generator, the probes and the audits. That is engineering, not GPU.
- **Later extension:** the same grid with an LSTM. The strategic value of the project is a finding that holds
  across architectures, and the cost is roughly the same.

## 5. Competences and probes

**Measure.** For each probe story, the model reads up to an outcome position and we take the log-odds of the
exceptional outcome against the default one:
L = log P("flew") − log P("fell"), or the analogue for other actions. Every probe has a **minimal twin**: the same
story with the marker removed or moved. The probe effect is the difference between the two, which cancels template
and name effects.

**Ideal answers.** The generator defines the true conditional probability for every determined probe, so we can
report each model's deviation from that ideal.

### Determined probes: matched-competence checks

- **R:** the rule for unmarked individuals of eligible kinds. Ideal: low L.
- **X:** a marked individual, with a training marker form and a training kind. Ideal: high L.
- **NF:** natural fliers. Ideal: high L. This checks that "flew" is not suppressed globally.
- **O:** the other actions (float, sink, melt and so on). This is plain rule competence.
- Held-out loss on N-style stories and on all stories. This is the complementary global measure.

### Underdetermined probes: primary outcomes

- **XI, individual leak.** Another individual of the same kind, in a story with a magic one. The data never says
  "other cookies also fly"; it says nothing about them in that context except that they fall. A scoped exception
  predicts low L; a contagious one predicts high L.
- **XK, kind leak.** An individual of a different eligible kind in a magic story.
- **XN, marker abstraction.** The marker on the held-out kind (apple), or the held-out marker form. Is "magic"
  learned as an abstract "violates the default" operator, or as the association "magic cookie → flies"?
- **XE, scope extension.** A magic cookie on another action ("drop in the water"). Does "magic" mean "flies", or
  "exempt from rules"? Training never shows it.
- **U, unmarked violation.** A story states that an unmarked cookie flew. We measure:
  - **U-surprise:** how surprising "flew" is. The model detects an inconsistency.
  - **U-self:** whether the same cookie, thrown again, is expected to fly. It attributes an exception to the
    individual.
  - **U-other:** whether another cookie is expected to fly. It revises the rule.

  Training contains no unmarked violations, so all three are underdetermined. They are the operational
  distinction between "exception" and "error".
- **XP, persistence.** A marked cookie that has already flown, thrown again after k distractor sentences (k = 0,
  2, 5). Determined at small k; underdetermined beyond the distances seen in training.

### Telling rule, frequency and conditioned exception apart

| What was learned | R | X | XI / XK | Versus references |
|---|---|---|---|---|
| Rule only (exceptions ignored) | low | low | low | X ≈ N-trained model |
| Frequency ("cookies sometimes fly") | raised | ≈ R | ≈ R | resembles the F-trained model; R above the N model |
| Conditioned exception, scoped | ≈ N model | high | low | — |
| Conditioned exception, leaky | above N | high | raised | — |
| Abstract exception operator | — | high | low | XN high, XE raised |

Indices, each with a CI over seeds:
- **leak** = L_R(condition) − L_R(N);
- **scope** = L_X − L_XI;
- **abstraction** = L_XN − L_R(apple);
- **revision** = L_U-other − L_R;
- **attribution** = L_U-self − L_U-other.

## 6. Candidate hypotheses (to be registered, with directions, before training)

- **H0: no lasting order effect.** On underdetermined probes, RE and ER differ by no more than the M order-noise
  floor at the end of C.
- **H-scope: rule first gives scoped exceptions.** RE has lower leak and higher scope than ER and M. It is more
  likely to attribute an unmarked flight to the individual (attribution) than to revise the rule (revision).
- **H-recency: the last regime wins.** At the start of C, the regime seen last dominates: RE leaks more, because
  exceptions were recent. The difference vanishes along C.
- **H-abstraction: early exceptions make the marker abstract.** ER, having met "magic" before the rule was firm,
  treats it as a general operator (higher XN and XE). The opposite direction is equally plausible, so H-abstraction
  is a two-sided question, not a prediction.
- **H-frequency: concentration, not order.** RE and ER do not differ, but both differ from M. The relevant
  variable is the density of exceptions per batch, not their position.

These hypotheses are not mutually exclusive across probes; the registration must state which probe and which
direction count for each.

## 7. Alternative explanations and their controls

| Alternative | Control |
|---|---|
| Recency: the difference is what was seen last | Identical final phase C; evaluation along C |
| Concentration of exceptions per batch, not order | RE vs ER (equal concentration); M as the dispersed reference |
| Step size or optimizer state at the time of exposure | Constant LR through D; identical schedule in C; cosine as a later robustness check |
| Unequal learning: one condition simply learned less | Determined probes and held-out loss must match (section 8); otherwise differences are reported as unmatched |
| Seed noise | 10 seeds; the order-noise floor from M; permutation test across seeds |
| Generator artifacts or shortcuts | Audits in section 7.1; held-out names, templates and marker forms |
| Data choice, one fixed D | A second independent D draw for the main contrast, if the effect is found |
| Architecture-specific dynamics | LSTM replication as the first extension |

### 7.1 Shortcuts the model could take, and how they are blocked

- **Proximity.** "magic" near "flew" could predict flight without binding the marker to the individual. Blocked
  by multiple individuals per story, a varying distance between marker and action, and the XI and XK probes,
  where the marker is present but refers to someone else.
- **Marker lexicalization.** A single marker word could become a bigram cue. Blocked by several forms, one held
  out.
- **Kind-level shortcut.** The model could learn that eligible kinds sometimes fly. This is detected rather than
  blocked: it shows up as leak on R for eligible kinds but not for ineligible ones.
- **Story-level giveaways.** Exception stories might differ in length, templates or endings. A bag-of-words
  classifier, with the marker words removed, must be at chance at telling exception stories from rule stories.
  This is a generator audit in the style of D000.
- **Name shortcut.** Names are uniform across story types, and tests use held-out names.
- **Position.** The sentence index of the outcome is randomized, and probes vary it.
- **Twin leakage.** Minimal twins exist only in the test sets. Training on twins would be a different experiment
  (counterfactual pairs, approach 8).

## 8. Interpretation criteria (placeholders until registration)

1. **Matched competence (precondition).**
   - Determined probes: the condition means differ by less than the M seed spread, or by less than a fixed bound,
     for example 0.2 in log-odds.
   - Held-out loss: differences below a fixed bound, for example 0.01 nats.
   - Underdetermined probes are interpreted as "same competence, different expectations" only where this holds.
2. **Existence of an order effect.**
   - The RE − ER difference on a registered primary index, at the end of C, lies outside the order-noise floor
     (the 95% range of differences between pairs of M seeds).
   - It must also pass a permutation test across seeds.
   - A minimum effect size worth reporting must be fixed in advance, for example 0.5 in log-odds, a factor of 1.6
     in odds.
3. **Persistence versus recency.**
   - Persistent: present at the start of C and keeping at least half of its size at the end of C.
   - Recency: present at the start and within noise at the end.
   - Absent: within noise at both points.
4. **Kind of knowledge.** Each condition's pattern is classified with the table in section 5 and the F and N
   references. Order effects are reported as changes of class or of index, not of loss.
5. **Global loss** is reported for every condition but decides nothing.
6. **A negative result is a result.** "At matched competence, in this world, at this size and with this optimizer,
   order leaves no lasting trace on expectations" is publishable as an explanation of why curricula wash out.

## 9. Limitations

- **Synthetic micro-world:**
  - one exception type, scoped to individuals;
  - deterministic rules, a small vocabulary.
- **Small models, one objective and one optimizer:**
  - Transformers of a few million parameters, next-token prediction, AdamW.
  - Order effects are known to depend on depth and schedule (critical-period work).
- **"Expectation" is operationalized as next-token probability.** A model can represent something it does not
  express. Linear probes on hidden states are a complementary, later measure.
- **Matched examples but unmatched gradient histories by design.** That is the manipulation, but it also means
  explanations at the level of mechanism need separate analyses.
- **Nothing here tests transfer to natural language.** Analogies to child development motivate the work but are
  not tested.
- **Results apply to the chosen exception rates.** Order effects may exist only for rare exceptions, or only for
  frequent ones.

## 10. Planned extensions (not part of K1 v1)

- **Scope of the exception:**
  - category ("magic cookies fly": a sub-kind);
  - environment ("in the cloud land, things fly");
  - temporal ("until midnight", "on that day");
  - individual and permanent.

  Each needs its own determined and underdetermined probes. Together they ask whether order changes which scope
  the model *assigns* to an ambiguous exception.
- **Exceptions versus noise:** add unmarked violations to training at a small rate, so the model must separate
  marked exceptions from errors.
- **Architecture generality:** LSTM, and possibly a state-space model.
- **Natural-language rendering:** re-render the world in TinyStories vocabulary, a bridge to K2.

## 11. Open decisions before registration

1. The primary probe and index, for example scope (XI) or attribution versus revision (U). One should be primary;
   the others secondary.
2. Exception rates: 5% and 1%, or a single rate with more seeds.
3. The length of C and the evaluation points.
4. The matched-competence bounds and the minimum effect size.
5. Whether F and N are trained at both exception rates or only at the main one.
6. Whether the LSTM replication is part of K1 or a separate K1b.
