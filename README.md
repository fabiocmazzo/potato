# POTATO

Predictive Object Tracking and Action Transition Operator.

POTATO asks whether a neural module specialized in entity interactions learns reusable action consequences better than generic memory does. The test bed is a deterministic, fully symbolic world with no natural language.

**Status:** the simulator and the dataset for experiment D000 exist and pass their checks. No neural network has been implemented or trained, so there is no result about the hypothesis yet.

## Running

```sh
uv run pytest                                            # tests, a few seconds
uv run python -m potato.show S5-4 0                      # print one episode in words
uv run python -m potato.gates results/D000/gates.json    # dataset checks, a few minutes
uv run python -m potato.calibrate                        # refit query selection, several minutes
```

Run `potato.calibrate` again after any change to the generator or to the shortcut rules.

## Documents

| Document | Content |
|---|---|
| [docs/research_question.md](docs/research_question.md) | The claim under test, its weak points, shortcuts and confounders |
| [docs/prior_art.md](docs/prior_art.md) | What already exists and what is left to learn |
| [docs/architecture.md](docs/architecture.md) | Equations for POTATO-A and POTATO-B, baselines, costs |
| [experiments/D000/protocol.md](experiments/D000/protocol.md) | Draft protocol of the first experiment, and the go/no-go recommendation |
| [experiments/D000/estimate_costs.py](experiments/D000/estimate_costs.py) | Analytic parameter and compute estimates (`python3 experiments/D000/estimate_costs.py`) |
| [projeto.md](projeto.md) | Original project brief |

## Rules of the project

- A negative result is a valid result. Failed seeds are reported.
- The protocol is frozen before official runs. Any later change to it gets a new experiment identifier.
- D001 to D004 (supervision, language transfer, narratives, gating) wait until D000 has been evaluated.
