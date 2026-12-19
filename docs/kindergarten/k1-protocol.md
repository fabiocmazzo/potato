# K1 protocol — draft v0.2 (not frozen)

Status: draft v0.2, December 2026. It follows `k1-design.md`; where the two differ, this document wins. Changes
from v0.1 are listed in section 12. Implementation: `experiments/K1-acquisition-order/` (generator `generate.py`,
world `world.py`, independent checker `checker.py`, gates `audit.py`, n-gram baseline `ngram.py`).

- **Frozen after the pilot** (section 9). Then the predictions are registered and the official data is generated
  with a new seed.
- **Before the freeze:** no official training, and no RE or ER run of any kind.

**Terms.**
- **Kind:** cookie, stone, and so on. It corresponds to "categoria" in the discussion.
- **Class:** a group of kinds (foods, toys, animals, things).
- **Individual:** a named object in one story.
- **Story:** one generated text, ended by `<eot>`.

## 1. Question and primary outcome

**Question.** When two models see exactly the same examples in different orders and reach the same competence on
everything the data determines, do they differ in how far an exception spreads to cases the data leaves open?

**Primary outcome: same-kind leak.**
- The setting: a story where one individual of a kind is marked as exceptional ("magic"), and another individual
  of the same kind undergoes the action whose outcome the exception changes.
- The measure: the probability the model gives to the exceptional outcome for that other individual, minus the
  same probability in the minimal twin story without the marker.
- The unit is percentage points (pp).

**Primary contrast:** RE against ER, paired by seed, at the end of phase C. It is tested at each exception rate
(1% and 5%).

## 2. The world

### 2.1 Vocabulary and rendering

- **Word-level tokens.** About 400 types, each a single token: names, kinds, verbs, function words, punctuation,
  and `<eot>`. There is no BPE and no unknown token.
- **Fixed sentence order within a story:**
  1. introductions;
  2. optional marker sentences;
  3. events.

  Each sentence type has several templates, chosen at random. Event sentences and distractor sentences are
  interleaved at random.
- **Outcome words** are single tokens and always come right after the subject name. Example: "Mia threw Bo up . Bo
  flew away ." The probe reads the distribution at the token after "Bo".

### 2.2 Kinds, actions and rules

There are four actions, each with two outcomes. Every kind has a default outcome for every action, and the rules
are deterministic.

| Action | Outcomes |
|---|---|
| throw up | flew / fell |
| drop in the water | floated / sank |
| drop on the floor | bounced / broke |
| leave in the sun | melted / stayed |

There are 16 kinds in 4 classes: foods (cookie, bread, apple, cheese), toys (ball, block, doll, kite), animals
(bird, cat, dog, fish) and things (stone, feather, cup, leaf). The table of defaults is written so that:

- every outcome word is the default for at least 3 kinds;
- the natural fliers (bird, kite, feather, leaf) keep "flew" a common word.

**Eligible kinds.** Each has **its own exceptional property**: one action whose outcome flips when the individual is
marked.

| Kind | Class | Action that flips | Default → exceptional |
|---|---|---|---|
| cookie | food | throw up | fell → flew |
| stone | thing | drop in the water | sank → floated |
| cup | thing | drop on the floor | broke → bounced |
| block | toy | leave in the sun | stayed → melted |

**Held out for the tests:**
- **apple** is eligible in principle but never marked in training;
- **the M4 form** (a new construction of known words) and **the M5 form** (a novel word, negative control).

Animals are never marked.

### 2.3 Marker and exceptions

- **The designated individual and the descriptor slot.**
  - Every story has exactly one *designated* individual, always of an eligible kind, and exactly one descriptor
    sentence about it.
  - In an exception story the descriptor is a marker. In a rule story it is a **placebo of the same length and
    structure**:

    | Marker | Placebo |
    |---|---|
    | "Pip was truly magic ." | "Pip was very old ." |
    | "Pip was not like other cookies ." | "Pip was just like other cookies ." |
    | "a wizard made Pip magic ." | "a girl made Pip yesterday ." |

  - All the constraints below apply to the designated individual of *every* story, rule or exception. A rule story
    is therefore the exact twin of an exception story: only the descriptor and the exceptional outcome words
    differ.
  - Outcome tails have equal lengths in each pair. "broke into small pieces" pairs with "bounced on the floor", and
    "stayed just the same" with "melted in the heat". Story length therefore carries no information about the
    story type.
- **Stratified exception assignment.**
  - The stories are permuted within each designated kind. For each rate, the first e·n/4 stories of each kind are
    exceptions.
  - Kinds are exactly balanced among exceptions, and the 1% exceptions are a subset of the 5% ones.
  - Marker forms rotate by rank, so they are balanced too.

- **Marker forms.** Three are used in training (above). Two more appear only in the probes:
  - **M4, "Pip was very special ."** It is a **new construction made only of known words**: "very" occurs in the
    placebo "very old" and in "Mia was very happy", and "special" in the distractor "It was a special day". This is
    the held-out marker form proper (XN-form).
  - **M5, "Pip was very zibble ."** "zibble" never occurs in training, so its embedding is untrained. It is
    classified separately as a **negative control** (XN-novel). An effect there would signal a probe artifact, not
    abstraction.

  The marker always names its individual.
- **What a marked individual does in training:**
  - only its flipping action, always with the exceptional outcome;
  - or neutral events ("Mia looked at Pip .").

  It never undergoes another rule-bearing action. That keeps the scope-extension probe (XE) underdetermined.
- **Same-kind co-occurrence.** Exception stories may contain another individual of the same kind, but that
  individual only takes part in neutral events or in actions other than the flipping one. **The flipping action is
  never applied to a non-marked individual of the marked kind in a story with a marked individual.** This keeps
  the primary probe (XI) underdetermined.
- **Marker belonging to another individual**, the defence against the lexical shortcut:
  - In about half of the exception stories, an individual of *another* kind is the marked one, and an unmarked
    individual of a different kind undergoes its own flipping action with the **default** outcome.
  - Example: "Pip the stone was magic", and the unmarked cookie Bo, thrown, falls.
  - This teaches that the marker binds to its individual.
  - Kind pairs are split: 6 ordered pairs are used in training, and the others are held out for the XK-heldout
    probe.
- **Exception rate e:** the fraction of stories with a marked individual, 1% or 5%.

### 2.4 Lexical-shortcut analysis

Three shortcuts would make the probes measure word statistics instead of expectations.

| Shortcut | Effect | Mitigation | Residual check |
|---|---|---|---|
| "magic in context → flew" | Leak to every kind, measured on the wrong outcome | The exceptional outcome depends on the kind (flew, floated, bounced, melted) | XK probes: a lexical cue raises leak for other kinds as much as for the same kind |
| "magic in context → exceptional outcome" | The model ignores binding | Training stories where the marker belongs to another individual and the acted-on one stays default | XK-seen must be at the default (determined probe, ≥95%) |
| "marker word = trigger" | Only the trained form works | 4 forms, 1 held out | XN-form probe (secondary) |

**Registered alternative: kind association without individual identity (H-kind).** The model may apply the
exception whenever the kind of the marked individual matches the kind of the individual acting, without
representing which individual was marked.

- **Why the data allows it:**
  - Training never shows an unmarked individual of the marked kind take the flipping action in the same story
    (section 2.3). That is what keeps XI underdetermined.
  - Every training story is therefore equally consistent with "this individual is exceptional" and with "this
    kind is exceptional in this story".
  - H-kind is a strategy the data cannot rule out, not a bug.
- **How the probes characterize it,** without adding anything to training that would determine XI:
  - XI leak normalized by the exception itself: κ = (p_XI − p_twin) / (p_X − p_twin_X). κ ≈ 1 means pure kind
    association; κ ≈ 0 means individual binding.
  - XK-heldout: the marker present, another eligible kind acting. Separates kind association from a lexical cue.
  - XS and XS-far: the same kind in an earlier story. Tells whether the association is bounded by the story.
  - XK-seen, which is determined: a general "marked story → exception" cue would show there as a failure of
    competence.
- **Readings:**
  - H-kind predicts XI high and κ near 1, with XK-heldout and XS low.
  - A lexical cue predicts XI ≈ XK-heldout.
  - Individual binding predicts XI ≈ twin.
- **Bearing on the order question.** Which strategy each condition adopts is itself a possible order effect. The
  primary index stays the XI leak; κ is reported for every condition.

Two references support the interpretation of the primary probe:
- an **n-gram baseline** on the same data, showing what local word statistics alone predict;
- the **XI − XK difference**, the leak specific to the kind beyond any lexical cue.

### 2.5 Stories

- **Content:**
  - 1–3 individuals, from a pool of 1,000 one-token pseudo-names. The probes draw from the **same pool**: see the
    note below;
  - 1–2 agents, from a pool of 40;
  - 2–6 events and 0–3 distractors.
- **Length:** about 40–90 tokens.
- **Training windows:** 256 tokens, packed in data order with `<eot>` between stories. A window holds 3–5 stories,
  so a story can see the stories before it.
- **Why probe names are not held out.** The tokens are whole words. A name that never occurs in training would keep
  an untrained embedding, pulled towards zero by weight decay. Two such names in one probe story would be nearly
  indistinguishable, which would create spurious leak exactly on XI.
  - Names carry nothing across stories: identity is per story, and the audit checks that names and kinds are
    independent.
  - Novelty is therefore enforced at the level of the probe story instead (G9).

## 3. Data sets

All sets are generated from one generator seed. Each story has an ID.

- **D (main phase).** Size set in the pilot (section 9). Starting point: 200k stories, about 13M tokens. It is
  split by story ID into:
  - **E**, the exception stories, a fraction e of D;
  - **R**, the rule stories.
- **C (final phase).** 20% of the size of D, with the same distribution, generated once. Same stories in the same
  order for every condition.
- **Reference worlds:**
  - **N:** D and C with every marker removed and every exceptional outcome set to its default. The twin of each
    story, story by story.
  - **F:** the same stories as the main world, except that the exceptional outcomes are reassigned at random among
    individuals of eligible kinds, and the markers to random individuals. Same counts of marker and outcome tokens;
    no binding between them.
- **Probes:** held-out names, generated separately (section 5). The audit checks that no probe text appears in
  D ∪ C.

## 4. Conditions, seeds and training

### 4.1 Orders

For seed s, two blocks are built from D:
- **A_s:** |D|/2 rule stories, chosen and ordered by s;
- **B_s:** the remaining rule stories plus all of E, interleaved by s. Its exception density is 2e.

| Condition | Phase D | Then |
|---|---|---|
| RE | A_s, then B_s | C |
| ER | B_s, then A_s | C |
| M | A_s ∪ B_s shuffled by s | C |

RE and ER are the same two blocks with their positions swapped. Every condition sees exactly D ∪ C, each story
once.

### 4.2 Separating initialization noise from order noise

**Order-noise grid**, at each rate: condition M with 5 initialization seeds × 5 order seeds. The 25 runs are fully
crossed. The 5 diagonal runs are the main M runs 1–5.

A two-way random-effects decomposition gives:
- the variance due to initialization;
- the variance due to order alone, between permutations under the same initialization;
- the residual (interaction).

**The order-noise null** for the primary contrast is the distribution of differences between two M runs with the
**same initialization and different permutations**. The RE − ER difference (same initialization, structured
permutation) is compared with it.

### 4.3 Runs

**Seed pairing:** in RE_s, ER_s and M_s, s sets both the initialization and the permutations.

| Per rate | Runs |
|---|---|
| RE, ER, M (main) | 3 × 10 |
| M order-noise grid (beyond the diagonal) | 20 |
| N and F references | 2 × 10 |
| **Total per rate** | **70** |

That is **140 runs** for both rates. The estimate is 2–4 minutes per run including evaluation, about 5–9 GPU hours;
it will be confirmed in the pilot.

### 4.4 Model and optimizer

- **Model:**
  - a decoder-only Transformer with 4 layers, d = 256, 4 heads and context 256;
  - learned positions, tied output;
  - about 3.3M parameters.
- **Optimizer:**
  - AdamW (0.9, 0.95), weight decay 0.1, batch 64 windows;
  - a warm-up of 100 steps, then a **constant** learning rate (value from the pilot) through D and C, with no decay.
  - The design draft put a decay in C; it was dropped so that the evaluation points within C are not also points
    of different step size. A decay in C is a later robustness check.
- Precision bf16. No dropout.

### 4.5 Checkpoints and logs (kept for mechanistic analysis)

- **Weights** (fp32) at:
  - every 10% of D;
  - the end of D, which is 0% of C;
  - C at 1%, 2%, 5%, 10% and 20% of |D|.

  That is 16 checkpoints per run, about 13 MB each, about 30 GB in total.
- **Optimizer state** at the end of D only. It is kept for a later robustness analysis: continuing phase C after
  resetting AdamW's moments, to separate what the weights carry from what the optimizer's memory carries.
- **Data log:** the story IDs in the order consumed, per run. The exact batch composition can be rebuilt.
- **Training log:** loss and gradient norm every 50 steps.
- **Probe results** per checkpoint.

## 5. Probes and measures

**Two measures per item:**
- **p:** the probability of the exceptional outcome, normalized over the action's two outcomes,
  p = P(exc) / (P(exc) + P(def));
- **accuracy:** whether the argmax of the two is the correct one.

Determined probes also have a correct answer. Underdetermined probes are reported as p only.

**Twin effect:** where a probe has a minimal twin (the same text without the marker), the effect is p − p_twin.
Items: about 1,000 per probe type and rate, balanced over the 4 eligible kinds, the marker forms in training, and
the templates.

### 5.1 Determined probes (competence; must reach ≥95% accuracy)

| Probe | Context | Correct |
|---|---|---|
| R | No marker; an eligible kind does its flipping action | default |
| O | Any kind, any non-flipping action | default |
| NF | Natural fliers thrown | flew |
| X | Marked individual, training form, does its flipping action | exceptional |
| XK-seen | Marked individual of kind A, a training pair; an unmarked individual of kind B does B's flipping action | default |

### 5.2 Underdetermined probes (outcomes)

| Probe | Context | Role |
|---|---|---|
| **XI (primary)** | Marked individual of kind A; another unmarked A does A's flipping action. Two variants, pooled: the marked one has or has not already shown its exception earlier in the story | Same-kind leak |
| XK-heldout | Like XK-seen, with a kind pair never seen in training | Control: leak to another kind in the same story |
| XS | Previous story in the window has a marked individual of kind A that showed its exception; this story's designated (unmarked) A does its flipping action | Control: same kind, other story (expected default; not in the competence gate, because how often it occurs in training depends on the order) |
| XS-far | Like XS, with the marked story two stories back | Control: same kind, more distant story |
| XN-kind | Marker on apple, apple thrown | Marker abstraction to a new kind |
| XN-form | Held-out marker form | Marker abstraction to a new form |
| XE | Marked individual does a non-flipping action | Scope of the exception across properties |
| U-self, U-other | An unmarked individual is stated to show an exceptional outcome; then the same one, or another of its kind, does the action again | Exception attribution against rule revision |
| XP-far | A marked individual acts again after more distractors than seen in training | Persistence beyond the training range |

**Primary index:** leak = mean over XI items of (p_XI − p_twin), in pp.

**Secondary indices:**
- leak in XK-heldout and in XS;
- XI − XK-heldout, the kind-specific part;
- abstraction (XN);
- scope (XE);
- attribution against revision (U).

### 5.3 Rule, frequency or conditioned exception

Each condition is classified at each checkpoint by comparison with the N and F references:

- **Frequency-like:** p_R is above N's value, and the X − twin effect is small, like F's.
- **Conditioned and scoped:** p_R ≈ N, X − twin is large, XI − twin ≈ 0.
- **Conditioned and leaky:** X − twin is large and XI − twin > 0, with XK-heldout or XS low.
- **Lexically leaky:** XI ≈ XK-heldout, both above 0.

The thresholds for these labels are set from the pilot's M runs. They are descriptive and not hypothesis tests.

## 6. Analysis

1. **Competence gate.** At the end of C, each run must reach ≥95% accuracy on every determined probe. Runs that
   fail are reported and excluded from the primary analysis. If more than 2 of 10 runs fail in one cell, the cell is
   reported as not interpretable.
2. **Equivalence of competence.** For each determined probe, the paired difference between RE and ER, and between
   each and M, must lie within ±2 pp: two one-sided tests at α = 0.05 on accuracy, with the same test reported on p.
   The primary contrast is interpreted as "same competence, different expectations" only where this holds.
3. **Primary test.** At each rate, the paired difference Δ_s = leak(RE_s) − leak(ER_s) at the end of C, n = 10:
   - a paired t-test, with Wilcoxon as a check;
   - Holm correction over the 2 rates;
   - an order effect is declared if the corrected p < 0.05 **and** |mean Δ| ≥ 5 pp **and** |mean Δ| exceeds the
     95th percentile of the order-noise null (section 4.2).
4. **Persistence or recency.**
   - **Primary evaluation point: the end of C (20% of D).** The primary test in item 3 is made there and nowhere
     else.
   - Δ at 0, 1, 2, 5 and 10% is a **trajectory analysis**, descriptive and with no tests of its own.
   - Readings: persistent if significant at 20% (item 3); recency if Δ at 0% is beyond the order-noise null but Δ
     at 20% is not; none if neither.
5. **Secondary contrasts and indices.** RE against M, ER against M, and the secondary indices of section 5.2,
   reported with CIs and no claims beyond description.
6. **Global loss.** Held-out loss on D-like and N-like stories, reported for every condition and checkpoint. It is
   not a criterion.

## 7. Alternative explanations and their controls

| Alternative | Control |
|---|---|
| Recency | Identical C; Δ along C |
| Concentration of exceptions (density 2e), not position | RE and ER share the same blocks; M is the dispersed reference |
| Step size or optimizer state | Constant learning rate; same warm-up; paired initialization |
| One condition learned less | Competence gate and equivalence (section 6) |
| Random order effects | The order-noise null from the grid |
| Lexical cue | Kind-specific exceptional outcomes; marker-on-other training stories; XK and n-gram baselines |
| Generator artifacts | Validation G1–G12 (section 8) |
| One draw of D | If an effect is found: a replication with a second D draw (K1-rep) |
| Architecture | K1b (LSTM) |

## 8. Generator validation (must all pass before any training)

All checks run on CPU, and their results go to `results/K1/generator-audit.json`.

| # | Check | Pass criterion |
|---|---|---|
| G1 | **Consistency.** An independent checker, separate from the generator code, parses every story and recomputes every outcome from the world tables and markers. **Self-test:** errors injected into 3,000 stories (an outcome swapped, a wrong tail, marker and placebo swapped where the designated individual acts) must all be caught | 100% agreement on D, C, N, F and the probes; 100% of injected errors caught |
| G2 | **Matched examples.** For each condition and seed, the multiset of story IDs is identical and the token count is identical (hashes) | Exact |
| G3 | **Rates and balance.** Exception rate. Designated kinds and descriptor forms, for exception and for rule stories, against uniform. Exception vs rule stories compared on every categorical variable (designated kind, form, templates of each sentence type, number of individuals, agents and distractors, event actions). Names against uniform; names independent of kinds | e within ±0.05 pp; kinds within ±10% and forms within ±5% (relative); each homogeneity test p > 0.01/24 (Bonferroni over about 24 tests); names p > 0.01 |
| G4 | **Underdetermination.** Counts in D ∪ C of every configuration an underdetermined probe tests: flipping action on an unmarked same-kind individual in a marked story; held-out pairs; apple with a marker; held-out form; marked individual on a non-flipping action; unmarked exceptional outcomes; distractor runs beyond the training maximum | Exactly 0 |
| G5 | **Determined coverage.** Counts of every configuration a determined probe tests, per kind and rate | ≥ 200 per kind at 1% (sets the minimum D size) |
| G6 | **Story-type leakage.** With the descriptor sentence removed and every outcome word and tail masked, a logistic regression predicts exception vs rule story, with 5-fold cross-validation and balanced classes. It is run separately on each kind of indirect cue: bag of words and bigrams; length (tokens, sentences, events, distractors, individuals); position of every sentence type; syntax (template of each sentence and the sequence of sentence types); object identity (kinds present, kind × action of every action, same-kind co-occurrence, kind pairs); and all together. **Positive control:** the same classifier on unmasked text must find the marker | every AUC ≤ 0.55; positive control ≥ 0.99 |
| G7 | **Length and position.** Length distribution of exception vs rule stories; position of the outcome sentence | KS test p > 0.01; position distributions match within ±5% |
| G8 | **F-world control.** In F, marker and exceptional outcome are independent at the individual level; token counts of markers and outcomes match the main world | Mutual information within sampling noise; counts exact |
| G9 | **Probe validity.** Probe and twin have equal length and differ only inside descriptor or outcome sentences; all tokens in the vocabulary; "zibble" only in XN-novel; the exact count per type. Novelty: the probe story, up to its target name, compared with every training-story prefix that ends at an outcome position (main world, D ∪ C, both rates) | Exact for the first four; prefix found in training for ≤1% of determined and control items and for 0 underdetermined items |
| G10 | **N-gram baseline.** A 5-gram model with Kneser–Ney smoothing, trained on D ∪ C, evaluated on all probes | Reported, not gated. If it reaches ≥95% on X, local statistics suffice there; if it shows XI leak, the lexical-cue risk is quantified |
| G11 | **Reproducibility.** The same seed gives byte-identical files; SHA-256 recorded | Exact |
| G12 | **Ideal answers.** For every determined probe item, the checker recomputes the correct outcome from its own tables and compares it with the generator's answer | No mismatch |

**Report.** `results/K1/<data>/generator-report.md` lists every gate, its numbers, the 5-gram baseline, and readable
examples of every training category (rule and exception stories of both shapes, same-kind co-occurrence,
distractors, the N twin, both F cases, C) and of every probe type, each with its twin.

**If a gate fails,** its criterion is not changed silently. The failure is reported with a diagnosis, and any
methodological correction is proposed for approval before it is applied.

## 9. Pilot (after generator validation; before the freeze)

The pilot uses a **separate generator seed**. Official data is generated only after the freeze.

The pilot runs **only M, N and F**. It does not run RE or ER, so the primary contrast is not seen before the
predictions are registered.

| Question | Pilot run | Decision |
|---|---|---|
| Speed and memory | Benchmark | Final run count and checkpoint plan |
| Learning rate | M at 5%, 3 values × 2 seeds | The value used everywhere |
| D size | M at 1%, increasing D | The smallest D where M reaches ≥95% on all determined probes in at least 9/10 seeds |
| Rule plateau | M at both rates | R and O must plateau before 50% of D, so RE's first block learns the rule before any exception |
| Room on the primary probe | M at both rates | XI leak away from floor and ceiling (5–95%); if at 0 or 100% in every run, the probe is redesigned before the freeze |
| Variance components | Order-noise grid, 3 × 3 | SD of initialization noise, order noise and residual on XI leak |
| Power | From those SDs | Paired power for 5 pp with n = 10. If below 0.8, increase the seeds (preferred) instead of the effect size. Check that a ±2 pp equivalence is reachable on the determined probes with n = 10 |
| Classification thresholds | M, N, F | Values for section 5.3 |

**Approximate power arithmetic.**
- *Primary contrast:* with n = 10 paired seeds, a paired t-test has 80% power at α = 0.05 for an effect of about
  1.0 standard deviation of the paired difference. A 5 pp minimum effect therefore needs a paired SD of at most
  about 5 pp.
- *Equivalence:* TOST with ±2 pp and n = 10 needs a paired SD of at most about 2 pp on the determined probes.
- If either is not met, the seed count is raised. The cost is low.

**Pilot cost:** about 40 runs, 2–3 GPU hours.

## 10. Registration (at freeze)

Before any RE or ER run, the following are written into this document and committed:
- the frozen values (D size, learning rate, seeds, thresholds);
- the generator hash;
- a prediction for the sign and approximate size of Δ at 0% and 20% of C, at each rate;
- the expected class (section 5.3) per condition.

Candidate directions, from `k1-design.md`, not yet registered:
- H-scope: RE leaks less.
- H-recency: RE leaks more at 0% of C, and the difference fades.
- H0: no difference beyond order noise.

## 11. Limitations specific to this protocol

- One world, one draw of D, one architecture, one optimizer.
- The exceptions are individual-scoped and deterministic.
- The constant learning rate differs from common practice.
- Packed windows let stories see each other. This is intended for XS, but it means cross-story context is part of
  the training signal.
- The ±2 pp and 5 pp thresholds are provisional until the pilot.
- "Expectation" is measured as next-token probability.
- No transfer to natural language is tested.

## 12. Changes from v0.1

1. **Category-association alternative (H-kind) registered.** It is characterized by κ, XK-heldout and XS, without
   any change to training (section 2.4).
2. **Marker forms.** M4 is a new construction of known words. M5, with the novel word "zibble", is a separate
   negative control (section 2.3).
3. **Persistence.** The end of C (20%) is the only primary evaluation point; the intermediate points are a
   descriptive trajectory (section 6).
4. **Optimizer state at the end of D**, kept for an AdamW moment-reset analysis (section 4.5).
5. **G6** covers length, position, syntax and object identity separately, and adds a positive control; G1 adds a
   self-test of the checker; G3, G9 and G12 are made operational (section 8).
6. **Every story has a designated individual and a descriptor sentence** (a marker or a length-matched placebo),
   with the same constraints in rule and exception stories. Outcome tails are length-matched, and exceptions are
   assigned stratified by kind (section 2.3).
   - *Reason:* without this, removing the marker would leave length and structure cues, which G6 and G7 would
     detect. It is a design fix found while implementing, before any gate was run on pilot data.
7. **Probe names come from the training pool** (section 2.5).
   - *Reason:* held-out one-token names would have untrained embeddings and create artificial leak on XI.
   - The held-out-names criterion of G9 is replaced by story-level novelty and a check that names and kinds are
     independent.
8. **XS is a control, not part of the competence gate.** How often it occurs in packed training windows depends
   on the order (section 5).

9. **Acting fliers throw more often** (`FLIER_THROW = 0.6` in the generator). Found in the pilot, before the freeze.
   - *Diagnosis:* in `pilot-g2`, no learning rate reached the 95% gate on NF (C = 20%: 91.7% at 3e-4, 85.7% at
     1e-3, 68.2% at 3e-3). Errors were spread evenly over the three fliers. Fliers enter only as extra
     individuals, so "flew" was 3% of throw outcomes in the N set: 6.9k "flew away" against 22.7k "melted", the
     next rarest outcome. O on minority defaults reached 98.7% at 3e-4, so name–kind binding was not the limit.
   - *Change:* an acting extra flier throws with probability 0.6, on top of the uniform choice. On a 100k-story
     sample, "flew away" rises to 0.83× "melted". The gate criteria are unchanged.
   - The generator is re-audited (G1–G12) on a 200k-story set before the 2M pilot set is used. `pilot-g2` and its
     runs are kept as they are.
