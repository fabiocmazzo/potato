# Where to spend the next GPU hours: K1-R or K2

> **Outdated, kept as written (note of 2026-12-19).** The K2 costs below were underestimated, and the K2 line has since
> ended (`k2-minimal-design.md`, sections 11 to 13). Do not use this comparison for a new decision.

Status: for decision, 2026-12-18. Costs come from measured speeds. Probabilities are my judgement, not measurements.

## 1. Is the synthetic world at diminishing returns?

**For the order question, yes, with one exception.** K1 has used 6.4 GPU hours over 39 finished runs, without
testing the order hypothesis once. Each round of the pilot found a problem in the instrument:

| Round | Runs, GPU | Found | About learning, or about our world? |
|---|---|---|---|
| g2, learning rate | 3, 0.5 h | Fliers too rare to learn | World |
| g3, 2M | 27, 3.0 h | Competence in 4/18 runs; order noise of 32–33 pp | Both |
| Binding probe on g3 | 0 | High accuracy without name–kind binding | **Learning** |
| 6M, first batch | 3, 1.0 h | Binding is acquired in steps; XI falls with it | **Learning** |
| 6M, second batch | 6, 1.9 h | The marker is learned as a fixed word per action | World |

Signs of diminishing returns:
- The audit grew to 12 gates and passed, and the main flaw still got through.
- Each fix added rules, and each rule opened another cue.
- The required seeds went from 10 to about 25 as the noise was measured.
- None of the findings says anything about natural language.

Against stopping now:
- The last flaw is simple, its cause is known, and two CPU checks would have caught it.
- The useful findings (binding arrives late, and accuracy can hide its absence) came from this world.

**Assessment:** one more revision is defensible, with a fixed stopping rule. An open series of revisions is not.

## 2. Comparison

| | K1-R | K2 minimal |
|---|---|---|
| Question | Does order change expectations at equal competence? | Does learned binding transfer to natural text? |
| New code | Revised generator, checker and audit; two probe types | Small generator, two-phase training, probes |
| Reused | Training, analysis | X001 tokenizer, data, training; binding-pair method from K1 |
| First go / no-go | ~1 h (stage 1) | ~0.1 h (stage A) |
| First look at the hypothesis itself | 5 h of pilot + 16 h = **~21 h** | **~2.5 h** |
| Confirmatory answer | ~21 h (two arms), ~29 h (three) | **~8 h** |
| Room in the outcome | Unknown; XI failed | Measured: ~60%, where 50% ignores identity |
| Noise | Known for XI, unknown for the new outcome | Unknown |
| If it is a null | Hard to read if the outcome has no room | Readable if ENGLISH moves the probe |
| Reach | One synthetic world | TinyStories, the project's target |
| Originality | Higher: no controlled study found | Lower: extends known work to entities, with a stricter control |

Expected value, as a judgement:

| | K1-R | K2 minimal |
|---|---|---|
| Chance of an interpretable answer | ~30% | ~65% |
| Chance that it is positive, if interpretable | ~25% | ~30% |
| GPU hours to the confirmatory answer | 21–29 | ~8 |
| Interpretable answers per 10 GPU hours | ~0.1 | ~0.8 |

The ratio is roughly 6–8 to 1 for K2. It would take K1-R at about 100% and K2 near 30% to bring them level, so the
conclusion does not depend on the exact numbers. It does depend on giving both questions the same value.

## 3. What would change this

- If the order effect is the project's main scientific bet, K1-R is worth its higher cost: K2 does not answer it.
- If K2's stage B shows paired noise above 10 points, its confirmatory cost grows and the gap narrows.
- If BIND fails stage A, K2 stops at almost no cost and K1-R comes back first.

## 4. Recommendation

1. **K2 stages A and B first**, about 2.5 h, with ENGLISH (0.6 h) if there is no difference.
2. **K1 closes as an exploration**, as it is. K1-R stays written and is not implemented for now.
3. **Return to K1-R** after K2's stage B, with at most one revision and the stopping rules of its section 5.
