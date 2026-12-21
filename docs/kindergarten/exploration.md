# Project Kindergarten — first exploration (no code, no training)

Status: exploratory discussion, December 2026, second critical pass. Nothing here is a protocol; the first
preliminary design is in `k1-design.md`. The motivating observations from
X001, X002 and X002-B (entity persistence, resource conservation, identity, causal coherence) are qualitative and
were not measured as such; they motivate the questions but are not evidence for any answer.

Central question, as posed: can a prior or complementary stage that teaches "fundamental knowledge" improve
language acquisition, sample efficiency, causal coherence and generalization in small models?

The short answer of this review: **the question as posed bundles at least four different claims, the literature
supports one of them reasonably well (structured synthetic data can install reusable computational mechanisms that
speed up language learning), is mixed on a second (grounding helps word meaning in small data), and is mostly
silent on the two that motivate the project (world knowledge acquired first transfers into text; the order
"regularity first, exception later" changes how a model separates rule, exception, fantasy and error).** The last
one is the least explored and the most testable at our scale.

---

## 1. Critical literature review

### 1.1 Pre-pretraining on formal, symbolic and procedural data

- **Papadimitriou & Jurafsky (2020), TILT.** LSTMs pretrained on music or Java code had lower perplexity on
  Spanish afterwards, with no shared vocabulary. Crucially, a *non-recursive* parenthesis control gave gains as
  large as the recursive one, so the result shows that *something* structural transfers, not that hierarchy is
  what transfers. [EMNLP 2020](https://aclanthology.org/2020.emnlp-main.554)
- **Hu, Petty, Shi, Merrill & Linzen (2025), "Between Circuits and Chomsky".** Pre-pretraining on formal languages
  with hierarchical dependencies (k-Dyck variants) reached the same natural-language loss with about a third fewer
  tokens, improved linguistic generalization, and the attention heads learned on the formal language were reused.
  Support for the second hypothesis (the language should fit the architecture's computational limits) was modest.
  This is the strongest positive result for "learn a mechanism first, then language".
  [arXiv 2502.19249](https://arxiv.org/abs/2502.19249), [ACL 2025](https://aclanthology.org/2025.acl-long.478/)
- **Shinnick et al. (2025).** Small transformers pretrained on procedural data (formal languages, cellular
  automata) gain specific algorithmic capabilities; different rules install structure in different places
  (attention vs MLP), and these can be composed. A January 2026 follow-up ("Procedural Pretraining: Warming Up",
  not read in full here) reports reaching the same loss with 55–86% of the data. Structure transfers, and which
  structure depends on which rule. [arXiv 2505.22308](https://arxiv.org/abs/2505.22308),
  [arXiv 2601.21725](https://arxiv.org/abs/2601.21725)
- **Krishna, Bigham & Lipton (2021).** Pretraining for summarization on *nonsense* text with summarization-like
  synthetic tasks recovered about 95% of T5's ROUGE-1 gain on two benchmarks (CNN/DailyMail and Rotowire), but only
  about 37% on average on the other two. So the result is benchmark-dependent: for some tasks most of the benefit
  needs no knowledge, for others most of it does. It is a strong alternative explanation to rule out in each case
  (**optimization and generic mechanisms, not knowledge**), not a general demonstration that knowledge does not
  transfer.
  [Findings EMNLP 2021](https://aclanthology.org/2021.findings-emnlp.273)
- Related, from memory and not rechecked here: Chiang & Lee (2022) and Ri & Tsuruoka (2022) on artificial-language
  pretraining; Wu et al. (2022, "Insights into pre-training via simpler synthetic tasks"), which found simple
  synthetic tasks recover a large fraction of pretraining benefits. All point in the same direction.

**What is demonstrated:** synthetic structured data can install reusable *mechanisms* (attention patterns for
matching, copying, nesting) that accelerate later language learning. **What is not:** that it installs
*knowledge about a world*. Every result above is compatible with "it taught the model how to attend", none
requires "it taught the model what boxes are".

### 1.2 Entity and state tracking — the closest match to what we observed

- **Kim & Schuster (2023).** Entity tracking (contents of boxes after moves) does not surface from text-only
  pretraining in models of the GPT-3 generation; it appears in models with code in the mix. A small T5 can learn it
  when trained on the task. [ACL 2023](https://aclanthology.org/2023.acl-long.213/)
- **Kim, Schuster & Toshniwal (2024).** Continued training on large amounts of code improves entity tracking; math
  training does not consistently help. This is direct evidence that *a non-narrative domain with explicit state
  (variables, assignment)* transfers to tracking state in natural language.
  [arXiv 2405.21068](https://arxiv.org/abs/2405.21068)
- A BabyLM 2025 workshop paper (LLM-simplified text, 28M–500M models from scratch) reports entity-tracking gains,
  with simpler text helping linguistic tasks and more complex text helping world knowledge and entity tracking —
  an order/complexity effect, but confounded by the LLM rewriting.
  [BabyLM 2025 proceedings](https://aclanthology.org/volumes/2025.babylm-main/)
- Recent probing (2026, read only as abstracts) suggests models assemble state on demand from context rather than
  maintaining a world state incrementally. [arXiv 2605.30233](https://arxiv.org/abs/2605.30233)

This is the most directly relevant thread: **the code → entity tracking result is a natural experiment in
"pre-linguistic structure helps language about the world".** Its mechanism is not known; it might be variable
binding, it might be long-range exact copying.

### 1.3 Curriculum learning and "starting small"

- **Elman (1993)** reported that a recurrent network learned a grammar only when starting with simple sentences or
  limited memory. **Rohde & Plaut (1999)** failed to replicate this with the same setup and found starting with
  full complexity better, once the grammar had semantic constraints. The canonical developmental argument for
  curricula already had its negative result 25 years ago.
  [Rohde & Plaut 1999](https://www.cnbc.cmu.edu/~plaut/papers/pdf/RohdePlaut99Cog.startingSmall.pdf)
- **Wu, Dyer & Neyshabur (2021), "When do curricula work?".** Over thousands of orderings, curricula give marginal
  gains; random order matches or beats curriculum and anti-curriculum, except under a limited compute budget or
  noisy labels. [ICLR 2021](https://arxiv.org/abs/2012.03107)
- **BabyLM.** In the first challenge, curriculum submissions were numerous and "largely unsuccessful"; CLIMB tried
  vocabulary, data-order and objective curricula with no consistent gain. In 2025, the best results came from
  objectives and architectures, and from the new interaction track (feedback from teacher models).
  [Findings 2023](https://arxiv.org/abs/2504.08165), [CLIMB](https://arxiv.org/abs/2311.08886),
  [Findings 2025](https://aclanthology.org/2025.babylm-main.28)

**This is the strongest argument against the project's naïve form.** "Simple first" has been tried many times and
mostly fails to beat shuffled data on standard metrics. Two caveats keep the question open: (a) these curricula
order *difficulty of the same kind of data*, not *kinds of knowledge*; (b) they measure aggregate benchmarks, not
the specific capacities the project cares about (rule vs exception).

### 1.4 Order effects that do persist

- **Achille, Rovere & Soatto (2019), critical learning periods.** A deficit in the first epochs (blurred images)
  leaves a permanent gap; a deficit later does not. Deficits that keep low-level statistics (flipping) do not.
  Kleinman et al. (2024) find critical periods even in deep linear networks and tie them to depth and data
  structure. [arXiv 1711.08856](https://arxiv.org/abs/1711.08856), [arXiv 2308.12221](https://arxiv.org/abs/2308.12221)
- **Hu et al. (2025)** above: the formal-language heads persist and are reused — an order effect that helps.
- The opposite pull is well known: in SGD the most recent data dominates what is *expressed* (catastrophic
  forgetting, fine-tuning overriding pretraining). So there are two forces: early data shapes *representations*,
  late data shapes *behaviour*. Which one wins for "cookies don't fly" then "this cookie flies" is not known.

### 1.5 Grounding: perceptual, interactive, symbolic

- **Perceptual.** Yun, Sun & Pavlick (2021): vision-and-language pretraining did not improve lexical semantics over
  text-only. Amariucai & Warstadt (2024): multimodal pretraining from scratch neither hurt nor consistently
  helped. Shi et al. (2023): visual grounding helps word meaning almost only in the low-data regime, and is
  cancelled by rich text. LexiContrastive Grounding (2024) is the main positive counterexample, from a specific
  objective. Vong et al. (2024, Science) learned word–referent mappings from one child's head-camera video.
  [Yun et al.](https://aclanthology.org/2021.findings-emnlp.370), [Amariucai & Warstadt](https://arxiv.org/abs/2402.17936),
  [Shi et al.](https://arxiv.org/abs/2310.13257), [LexiContrastive](https://arxiv.org/abs/2403.14551)
- **Intuitive physics from perception.** PLATO (Piloto et al., 2022) passed violation-of-expectation tests
  (persistence, solidity, continuity) only with object-centric representations; flat models of equal size did not.
  V-JEPA (Garrido et al., 2025) reached high IntPhys accuracy from natural video without built-in objects, arguing
  against hardwired core knowledge, though later IntPhys 2 results are weaker.
  [PLATO](https://www.nature.com/articles/s41562-022-01394-8), [V-JEPA](https://arxiv.org/abs/2502.11831)
- **Physical dynamics into language: PIGLeT (Zellers et al., 2021).** The closest prior work to "learn the world,
  then attach language". A dynamics model trained on 280k interactions in the THOR simulator (symbolic object states:
  125 object types, 42 attributes, 20 actions) is coupled to a language model; it predicts the result of an action
  described in English correctly over 80% of the time, beating a text-to-text model about 100× larger by over 10
  points. What it shows: knowledge acquired in a non-linguistic state space can be *used* through language, and that
  separating dynamics from language is sample-efficient. What it does not show: transfer into a language model's own
  weights, transfer to unseen object types, or anything about acquisition order; the interface is trained on
  aligned data, and the states are given by the simulator, not perceived.
  [ACL 2021](https://aclanthology.org/2021.acl-long.159)
- **Interactive.** Situated agents (Hill et al., 2020, "Environmental drivers of systematicity") generalize better
  with egocentric, embodied input; BabyAI and TextWorld show that interactive language learning is very
  sample-hungry. BabyLM 2025's interaction track is interaction with a teacher, not with a world.
- **Symbolic.** A synthetic text world (bAbI, TextWorld, our D000) is grounding in a symbolic simulator: the model
  sees states and events as tokens. Its limit is circular: the "world" is a second language, and a model can
  learn the generator's grammar without any concept the generator intended (annotation artifacts; Gururangan et
  al., 2018). Harnad's (1990) symbol grounding problem is not solved by more symbols; Bender & Koller (2020)
  argue meaning cannot be learned from form alone; Bisk et al. (2020) argue experience grounds language. None of
  this decides whether symbolic pre-training *helps*, only that it does not *ground*.

### 1.6 What text alone gives small models

- **Zhang, Warstadt, Li & Bowman (2021).** In RoBERTa-style models trained on 1M–1B words (and RoBERTa-base on
  ~30B), probes of linguistic features saturate around 10–100M words, while gains on commonsense and downstream NLU
  tasks keep coming at billions of words. [ACL 2021](https://aclanthology.org/2021.acl-long.90) This is an
  observation about *that regime*: natural web/book text, masked-LM objective, those model sizes and those
  benchmarks. It does not establish a fundamental lower bound. Natural text states world regularities rarely and
  implicitly; a corpus that states them densely (TinyStories, PIGLeT's simulator, a synthetic world) changes the
  ratio, and TinyStories-scale models already show coherence far beyond what the same token count of web text
  gives. Whether *specific* world regularities can be acquired from millions of words when the data is organized
  for them is exactly the open question, not a settled negative.
- **TinyStories (Eldan & Li, 2023).** A restricted vocabulary and simple stories let 1–30M models write coherent
  text, i.e. reducing the world's breadth buys coherence at small scale. Our X001–X002-B sit here.
- **Physics of Language Models 3.1 (Allen-Zhu & Li, 2024).** On synthetic biographies, facts are only *extractable*
  if the pretraining data presents each fact in varied forms; otherwise the knowledge is stored but unusable. A
  direct warning for synthetic curricula: a single template teaches association, not usable knowledge.
  [ICML 2024](https://proceedings.mlr.press/v235/allen-zhu24a.html)
- **Kauf et al. (2023).** LMs separate possible from impossible events well, but likely from unlikely poorly; the
  authors suggest this reflects a gap between linguistic and world knowledge.
  [Cognitive Science](https://arxiv.org/abs/2212.01488)

### 1.7 Inductive biases via data, not architecture

- **Chan et al. (2022).** In-context learning in transformers emerges from *data distribution* properties
  (burstiness, many rare classes, Zipfian skew); the same architecture with different data does not develop it.
  [NeurIPS 2022](https://arxiv.org/abs/2205.05055)
- **McCoy & Griffiths (2025).** Meta-learning on data sampled from a Bayesian prior distills that prior into a
  network that learns formal patterns from few examples and still learns English syntax. Contested: a 2026 comment
  argues the network overfits rather than behaving like a Bayesian learner.
  [Nature Communications](https://ideas.repec.org/a/nat/natcom/v16y2025i1d10.1038_s41467-025-59957-y.html),
  [comment](https://arxiv.org/abs/2608.12974)
- **Lake & Baroni (2023, MLC).** Systematic generalization obtained by meta-learning over many compositional tasks,
  not by architecture.

These support the side hypothesis — **data organization can matter as much as architecture**.

Our own X001–X002-B do **not** bear on it directly. X001 does use its slot memory (removing it costs 0.034 nats,
reading another story's slots costs 0.060); X002 uses the content path and hardly the bias; X002-B, bias only,
hardly uses the memory at all (+0.0006). They show that *how* a memory is connected to the host model decides
whether it is used; none of them pre-trained relational knowledge or tested its transfer, so they say nothing about
acquisition order or pre-training.

### 1.8 Regularities, exceptions and fantasy

- **Humans.** Nieuwland & van Berkum (2006): in a story where a peanut is in love, "the peanut was in love" stops
  being surprising (N400) and "the peanut was salted" becomes surprising. Discourse overrides world knowledge
  within a few sentences. LMs reproduce part of this with distributional statistics alone (Michaelov et al.,
  "Can peanuts fall in love with distributional semantics?", 2023). [arXiv 2301.08731](https://arxiv.org/abs/2301.08731)
- **Generics and defaults.** Leidinger et al. (2024) and Kirkpatrick & Sterken (2025): LLMs handle "birds fly,
  penguins don't" partly, but often treat generics as universal or lose the generic when given unrelated
  exemplars. [arXiv 2406.06590](https://arxiv.org/abs/2406.06590), [arXiv 2508.13718](https://arxiv.org/abs/2508.13718)
- **Not found:** any controlled study of whether *acquiring the default before the exception* (vs together)
  changes how a model represents the exception: as a local, scoped override (this cookie, in this story) or as a
  change of the rule (cookies sometimes fly). This seems open.

---

## 2. Separating the claims

The prompt asks to keep these apart; they predict different things, so they need different tests.

| Claim | What would show it | What would fake it |
|---|---|---|
| A. Knowledge about a world | Later text model assigns lower surprise to world-consistent continuations *about new entities* and higher to violations, beyond a text-only control | Memorized generator associations; lexical overlap between synthetic and test text |
| B. Representations useful for language | Faster natural-language loss curve, same final loss | Better optimization or initialization (Krishna et al.), learning-rate warm-up effect |
| C. Reusable mechanisms | Gains on structurally matched tasks with disjoint vocabulary; heads reused (Hu et al.) | Generic attention sharpening that any structured data gives |
| D. Generator regularities | — this is the null to reject | Any synthetic data |
| E. Memorized facts | Correct answers on seen entity–property pairs only | — |
| F. Rule application to novel cases | Correct predictions on new entities, new combinations, new surface forms | Template matching when test templates leak |

Grounding: **symbolic** (synthetic text world) can give B, C and possibly F within the symbol system; it cannot
give grounding in Harnad's sense. **Perceptual** has mixed evidence and is outside our budget beyond toy renders.
**Interactive** adds the one thing passive data cannot: the agent's action determines the next observation, so
causal structure is identifiable (interventions vs correlations). This is the strongest theoretical argument for
an interactive world, and the most expensive.

---

## 3. Map of hypotheses and their plausibility

| # | Approach | Mechanism it targets | Plausibility | Note |
|---|---|---|---|---|
| 1 | Synthetic simple texts teaching concepts | A, F | Low–medium | Risk D; TinyStories already *is* this, to a degree |
| 2 | Formal / symbolic languages | B, C | **High** (demonstrated) | Little to add unless we target entity binding specifically |
| 3 | Non-linguistic simulated worlds | C, maybe A | Medium | Must map into language later; the mapping is the hard part |
| 4 | Predicting consequences of actions (state transitions) | C, F | **Medium–high** | Code → entity tracking suggests it; cheap to generate |
| 5 | Later association of pre-linguistic representations with language | A | Low at our scale | Needs a shared interface; BabyLM multimodal evidence weak |
| 6 | Progressive complexity | B | Low | Largely negative literature (1.3) |
| 7 | Mixing synthetic with real corpus | B, C | Medium | Mixing usually beats staging for retention; confounds order |
| 8 | Counterfactual pairs | F, and rule vs exception | **Medium–high** | Minimal pairs isolate the variable; risk of teaching the pairing format |
| 9 | Transfer across representations | C | Medium | The interesting control: same world, different surface forms |
| 10 | Pre-trained specialized modules (POTATO-B) | C | Untested | X001 uses its memory through the content path; X002-B shows a bias-only interface is barely used. Pre-training the module's relational knowledge was never tried |
| 11 | *(new)* Meta-learning over many small worlds (MLC / McCoy-Griffiths style) | F | Medium | Teaches "worlds have rules", not one world's rules |
| 12 | *(new)* Generator-diverse synthetic data: same world, many generators/paraphrases | A vs D | High as a *control* | Allen-Zhu & Li: variety is what makes knowledge extractable |
| 13 | *(new)* Default-then-exception order | rule vs exception | **Open, testable** | See section 6 |

---

## 4. Strongest arguments against the idea

1. **Curricula mostly do not work** (Rohde & Plaut; Wu et al.; BabyLM). The prior must be low that a
   developmental ordering improves aggregate language modelling.
2. **Positive transfer is often partly explained by optimization, not knowledge** (Krishna et al.: 95% of the gain on
   two summarization benchmarks, 37% on the other two). Any gain we see will first need to beat a "structured
   nonsense" control, and the share it explains may differ by competence.
3. **Mixing dilutes staging.** Whatever is learned first is overwritten unless it is kept in the mix; once kept in
   the mix, order is no longer the manipulated variable.
4. **The generator is the world.** A synthetic world teaches the generator's regularities. Unless test data comes
   from an independent source (natural text, a different generator), a gain is uninterpretable. D000 has already
   shown how easily oracles and generator features leak.
5. **Scale may simply dominate.** In Zhang et al.'s regime, commonsense gains kept coming at billions of words. That
   is not a fundamental limit, but a 10M model on TinyStories may still be capacity-limited rather than
   order-limited; fixing order cannot add capacity. K1 sidesteps this by using a world small enough to be learned
   completely.
6. **The motivating failures may not be knowledge failures.** Entity persistence and conservation errors in 7M
   models could come from attention range, tokenization or sampling (temperature 0.8, top-40), not from missing
   world knowledge. They have not been measured with sampling controlled.
7. **Grounding arguments do not transfer to symbols.** If the appeal is "children learn from the world first", a
   symbolic simulator is not the world; the analogy carries less weight than it appears to.

---

## 5. Possible original contributions (not assuming originality)

- **Order of rule and exception** (section 6). Searches did not find a controlled study at small scale. Closest:
  generics/defeasible reasoning benchmarks (evaluation only), N400 fiction studies (evaluation only), critical
  periods (vision).
- **Mechanism-level account of "structure first" for entity binding**: does a variable-binding pre-pretraining
  (code-like assignment, box moves) install the same heads that later track characters in TinyStories? Extends Hu
  et al. from syntax to entities, and Kim et al. from large to small, controlled models.
- **A clean A vs D separation**: the same world rendered by several independent generators, tested on another
  generator. Simple, rarely done properly.
- **Data organization vs architecture, in one design**: the same small budget spent on architectural variants (we
  already have three) vs data variants, measured on the same targeted probes.

---

## 6. The cookie question

The sharpest form of it: **can two networks with the same linguistic competence, trained on exactly the same
examples, hold different expectations about how the world works only because of the order in which they met those
examples?** If yes, acquisition order is a variable of its own, separate from data and architecture, and it would
apply to any architecture. This section was too modest about it in the first pass; it is the core of K1.

Two worlds, the same final content:

- **Mixed:** cookies that do not fly and a magic cookie that flies appear together from the start.
- **Ordered:** first many stories where cookies never fly; later, stories with a magic cookie.

What could differ (hypotheses, not predictions yet):

- **H-scope.** After the ordered regime, the model treats flight as a *scoped* exception: high probability of
  flight only for the entity marked as magic, in that story; low for other cookies. In the mixed regime, it
  learns a weaker, *global* rate ("cookies sometimes fly"). Test: probability that a *different* cookie in the
  same story flies; probability a cookie flies in a story with no magic marker.
- **H-surprise.** Ordered training yields a larger surprise for an *unmarked* violation (a cookie flies with no
  explanation) than for a *marked* one, i.e. it separates exception from inconsistency. Mixed training separates
  them less.
- **H-recency (the null that could win).** SGD recency makes the last regime dominate: after the ordered regime,
  cookies fly more often everywhere (the exception leaks into the rule). This is the catastrophic-interference
  prediction, opposite to H-scope.
- **H-genre.** With fantasy marked by register ("Once upon a time, in a magic land"), both regimes learn a
  genre-conditional rule; order matters only without markers.

Measures that distinguish them need four kinds of continuation: rule-consistent, marked exception, unmarked
violation (inconsistency), and leaked exception (another entity). The quantity of interest is not loss but the
*pattern* across those four. Variables that would confound it: frequency of flight in total (must be equal across
regimes), position of the last regime relative to evaluation, learning-rate schedule (a cosine schedule makes the
late regime low-lr, which favours the early one — must be controlled, e.g. constant lr, or regimes swapped).

Three further distinctions are needed to read any of this (developed in `k1-design.md`):

- **Rule vs frequency vs conditioned exception.** A model can learn "cookies never fly" (rule), "cookies fly 2% of
  the time" (frequency), or "cookies don't fly unless marked, and then only the marked one" (conditioned
  exception). They predict different patterns across the probes, and each needs a reference: a world without
  exceptions, and the true conditional probabilities of the generator.
- **Persistent order effect vs recency.** All curricula should end with an identical final phase (same examples,
  same order, same learning rate), so that a difference that survives it cannot be due to what was seen last.
- **Scope of the exception.** Individual (this cookie), category (magic cookies), environment (in the cloud land),
  temporal (until midnight). K1 starts with the individual scope; the others are later variants.

At small scale this is cheap: a fully synthetic world with a handful of kinds and properties, a 1–5M model, tens
of millions of tokens. It does not need TinyStories, which avoids the scale objection (4.5) for this question.

---

## 7. Small experiments that distinguish competing hypotheses (sketches, not protocols)

1. **K1 — rule/exception order** (section 6). Synthetic world, 3 regimes: mixed, rule-then-exception,
   exception-then-rule; constant lr and swapped orders as controls; several seeds. Probe the four-way pattern.
   Distinguishes H-scope vs H-recency vs H-genre.
2. **K2 — structure vs knowledge.** Pre-pretrain on (a) a state-transition world (boxes and moves, with names),
   (b) the same transitions with names shuffled per step (structure without persistent entities), (c) nonsense with
   matched n-gram statistics, (d) nothing; then train on TinyStories with the same token budget. Measure loss curve
   and an entity-tracking probe (Kim & Schuster style, re-rendered in TinyStories vocabulary). Separates B/C from A.
3. **K3 — generator independence.** One world, three generators with different templates and vocabularies; train
   on two, test on the third. Separates A from D. Can reuse D000's world, with V2's generator as one of the three.
4. **K4 — data vs architecture budget.** Spend one budget on X001-like architecture variants and the same budget
   on the best data variant from K2; same probes. Directly tests the "data organization > architecture" claim.
5. **K5 — interaction vs observation** (later, optional). The same world where the model's own actions choose the
   next state, vs replayed trajectories from another policy. Tests whether intervention helps causal structure.
   Costly; only if K1–K3 show a signal.

K1 and K2 fit the RTX 4060 easily (1–10M parameters, under an hour per run).

---

## 8. Recommendations

1. **Start with K1 (rule/exception order).** It is the most original, the cheapest, needs no natural corpus, and
   each outcome is informative: H-scope would be a new positive result for ordered acquisition; H-recency would be
   a clean negative result explaining why curricula fail.
2. **Then K2**, because it tests the project's main claim (knowledge vs mechanism) against the strongest
   alternative explanation (optimization / generic structure), and builds directly on the code → entity tracking
   result.
3. **K3 as a standing control** for anything synthetic.
4. **K2 stays an independent line**, whatever K1 finds: K1 asks whether order shapes expectations within one world;
   K2 asks whether a pre-linguistic stage transfers into language. A negative K1 does not answer K2.
5. **Deprioritize** progressive-complexity curricula (negative literature) and perceptual grounding (budget, mixed
   evidence). Pre-training POTATO-B's relational knowledge is untested, not refuted; it can come later as a K2 arm.
6. **Success is defined by the specific competences probed** (rule, exception, scope, inconsistency); global loss is
   reported as a complementary measure and as a check that competence is matched.
7. **Before K2**, measure the motivating failures in X001 (entity persistence, conservation) with a small
   probe set and controlled sampling, so that a later improvement has a baseline.

---

## 9. Conceptual questions to answer before any protocol

1. What counts as "fundamental knowledge" operationally: a list of predicates (persistence, containment,
   conservation…) with test items, or anything a world simulator enforces?
2. Is the target natural language (TinyStories) or the synthetic world itself? Transfer to natural text is the
   interesting claim and the hard one.
3. What is the comparison budget: equal total tokens, equal compute, or equal natural-language tokens? Hu et al.
   count natural tokens saved; curricula papers count total tokens. The conclusion can flip.
4. How is "exception" marked: by an explicit property (magic), by genre, by nothing? Each is a different question.
5. Is the generator held fixed across conditions, and how is generator leakage measured?
6. What is a success for the "order" hypothesis: better aggregate loss, or a different *pattern* (scoped
   exceptions) at equal loss? The second is more plausible and more interesting, and must be stated in advance.
7. Mixed vs staged: is retaining the early data in the later mix allowed? If yes, order is confounded with mixing.
8. Seeds and effect size: X002-B's effects were ~0.001 nats; how many seeds are needed for the effects we expect,
   and what is the smallest effect worth chasing?
9. How does this relate to the POTATO research line: as a separate project, or as a way to give POTATO's slots
   something to bind (a world where identity matters)?

---

## Sources

Linked inline. Items marked "from memory" (Chiang & Lee 2022; Ri & Tsuruoka 2022; Wu et al. 2022; Elman 1993;
Bengio et al. 2009; Lake & Baroni 2023; Eldan & Li 2023; Hill et al. 2020; Harnad 1990; Bender & Koller 2020;
Bisk et al. 2020; Gururangan et al. 2018; Vong et al. 2024; Nieuwland & van Berkum 2006) were not rechecked in
this pass and should be verified before citing in a paper. 2026 preprints were read only as abstracts or snippets.
