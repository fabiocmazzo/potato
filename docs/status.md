# Project status: paused on 2026-12-19

No training is running and none is scheduled. Nothing below is an official result: the D000 protocol is still a draft.

| Line | State | Where |
|---|---|---|
| **D000**, unseen relational depth | Strong exploratory lead with one seed. **Not confirmed** | `experiments/D000/` |
| X001, X002, X002-B, slots on TinyStories | Finished, exploratory, no useful signal | `experiments/X00*`, `results/X00*` |
| K1, order of acquisition | Stopped as exploration. K1-R is proposed, not implemented | `docs/kindergarten/k1*.md` |
| K2 and K2-E, structure transfer | Closed by their own rules. The question stays open | `docs/kindergarten/k2*.md` |

## The result that matters most

Seed 100, trained on depths 1 to 3, effective location at depths 4 to 6 (exploratory sets, unweighted mean):

| POTATO-B | POTATO-A | GRU | POTATO-C | Best simple rule | Transformer | Transformer-L | Transformer+GRU |
|---|---|---|---|---|---|---|---|
| **87.8%** | 55.0% | 54.7% | 53.7% | 51.3% | 47.2% | 41.7% | 39.9% |

GRU did not learn the training task (56% on S0). Every component of POTATO-B exists in earlier work (`prior_art.md`).

## If the project resumes

1. Confirm D000 before anything else. From the pilot's measured times, POTATO-B, POTATO-C and the four generic baselines with 10
   seeds take about 67 GPU hours, without tuning or the W0 control.
2. Settle first what the protocol leaves open: the validity rule asks for 95% on S0, and at seed 100 POTATO-C (93.3%) and
   Transformer (92.3%) were below it; generator V1 or V2; tuning; W0. Then freeze the protocol.
3. If the advantage does not repeat, end the project with a documented negative result.

## Not in git

`data/` and `runs/` are ignored, so the checkpoints and training logs exist only on the machine that made them. Data sets can be
rebuilt from the generators. Checkpoints can only be retrained.
