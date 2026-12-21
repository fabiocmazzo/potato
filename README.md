# POTATO

**Predictive Object Tracking and Action Transition Operator.** A small research project that asks one question: does
a neural module built around **entities that exchange information while the state is updated** generalize better
than generic memory or a Transformer, when the task is to track who holds what and what is inside what?

**Status: paused (December 2026).** Nothing here is a confirmed result: the main protocol is still a draft and every model
was trained with one seed. [`docs/status.md`](docs/status.md) summarizes where each line stopped and what to do first if
the project resumes.

The project tries to find out where an idea fails, not to show that it works. Predictions and reading rules are written
down before each run, and negative results are kept. A diagnostic that has seen a result is never used to change the
official protocol.

## The main experiment: D000

A deterministic symbolic world with agents, objects, containers and places. Actions move things around, and some
**attempts fail silently** when a precondition is not met (for example, putting a box inside something the agent
cannot reach). Deciding whether an action succeeded therefore needs relations that may be several hops away. Models see
only the initial state, the actions and a final question, and are trained only on the answer.

Models are trained on containment depths 1 to 3 and tested on depths 4 to 6.

| Model | What it is |
|---|---|
| **POTATO-B** | One workspace per entity; the workspaces exchange messages for 8 rounds before each write |
| POTATO-A | Same parameters, write rule and decoder, but one shared workspace per event |
| POTATO-C | Same compute as POTATO-B, workspaces not bound to entities |
| Transformer, Transformer-L, GRU, Transformer+GRU | Generic baselines |

**Exploratory result** (seed 100, location accuracy at unseen depths 4 to 6, mean of the three):

| POTATO-B | POTATO-A | GRU¹ | POTATO-C | Best simple rule | Transformer | Transformer-L | Transformer+GRU |
|---|---|---|---|---|---|---|---|
| **87.8%** | 55.0% | 54.7% | 53.7% | 51.3% | 47.2% | 41.7% | 39.9% |

¹ GRU did not learn the training task (56% at trained depths).

This is the most promising lead in the repository, and it is **one seed on exploratory sets**. The planned confirmation
uses 10 seeds and has not been run. POTATO-B also costs about 5 times the arithmetic of POTATO-A. None of its
components is new ([`docs/prior_art.md`](docs/prior_art.md)): the question is whether this particular combination
generalizes, under a tightly controlled comparison.

Read more: [research question](docs/research_question.md), [architecture](docs/architecture.md),
[draft protocol](experiments/D000/protocol.md), [exploratory diagnostics](experiments/D000/exploratory/) (start with
`depth.md`).

## Side lines, all exploratory

| Line | Question | Outcome |
|---|---|---|
| [X001](experiments/X001-tinystories/) | Does POTATO-B's slot memory help inside a small Transformer trained on TinyStories? | The slots are used (removing them costs 0.034 nats) but do not bind to characters |
| [X002, X002-B](experiments/X002-slot-attention-bias/) | Does the memory work better as a bias on attention? | The bias is almost unused |
| [K1](docs/kindergarten/k1-pilot-6m.md) | Does the order in which a model learns a rule and its exceptions change its expectations? | Order moves when things are learned, but the effect varies a lot by initialization, and the generator had a flaw. Stopped; a revision ([K1-R](docs/kindergarten/k1r-generator-proposal.md)) is proposed |
| [K2, K2-E](docs/kindergarten/k2e-results.md) | Does a symbolic stage with persistent identity improve entity binding in English later? | No signal. A control taught the same world in English also failed the probe, so the test could not answer. The question stays open |

One finding cuts across K2-E: with this recipe, a competence learned in a first stage was mostly gone after about
200 steps of the second, even when both stages used English.

## Layout

```
src/potato/        D000: world simulator, data generation and gates, models, training, reports
tests/             tests of the simulator, data and models
experiments/       one folder per experiment: protocol or plan, code, exploratory notes
results/           numbers produced by the experiments (JSON, Markdown)
docs/              research question, architecture, prior art, Kindergarten designs, project memory
```

`data/` and `runs/` are not in the repository. Datasets can be rebuilt with the generators; checkpoints only by training again.

## Running

Requires Python 3.12+ and [uv](https://docs.astral.sh/uv/). The timings below are on an RTX 4060 Laptop GPU.

```sh
uv run pytest                                              # tests, under a minute
uv run python -m potato.show S5-4 0                        # print one D000 episode in words
uv run python -m potato.gates results/D000/gates.json      # dataset checks, a few minutes
uv run python -m potato.data train S0 20000 data/train-20k.npz
uv run python -m potato.train --arm POTATO-B --seed 0 --train data/train.npz --valid data/valid.npz --out runs/x
```

The TinyStories experiments use an extra dependency group and download the data from Hugging Face:

```sh
uv run --group x001 python experiments/X001-tinystories/prepare.py data/tinystories
```

Each experiment folder says in its header how to run its scripts.

## Notes

- The project brief that started the work is not published. Where documents mention `projeto.md`, they refer to it.
- X001, X002, K2 and K2-E use [TinyStories](https://huggingface.co/datasets/roneneldan/TinyStories) (Eldan and Li,
  2023). A few result files quote short TinyStories passages next to model continuations.
- The code and documents were written with the help of Claude Code.

## License

MIT, see [`LICENSE`](LICENSE). This covers the code and documents of this repository, not TinyStories.
