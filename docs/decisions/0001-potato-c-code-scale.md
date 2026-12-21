# 0001. Keep the unit scale of the POTATO-C workspace codes

- **Status:** accepted, 2026-12-14, before POTATO-C was trained for the first time
- **Scope:** `SlotModel("unbound")` in `src/potato/models.py`. No code changes.

## Context

A review pointed out that two learned tensors start at different scales:

| Tensor | Used in | Initial standard deviation |
|---|---|---:|
| `self.role` | POTATO-A, B and C, to mark the entities mentioned by an event | 1/√d ≈ 0.079 |
| `self.code` | POTATO-C only, to tell its 14 workspaces apart | 1.0 |

`docs/architecture.md` says that the code "takes the place of ρ_i", the role input. If the two were equivalent, the scales should match.

## What was measured

At initialization, 256 validation cases, three seeds, at the last initial fact:

| | Code at scale 1 | Code at scale 1/√d |
|---|---:|---:|
| Code contribution to the first layer (rms); the event gives 0.12 to 0.14 | 0.31 | 0.025 |
| Spread between workspaces at the start (z⁰) | 0.092 | 0.007 |
| Spread between workspaces after 8 rounds | 0.002 | 0.0001 |

In POTATO-B, workspaces differ mainly through the entity's state `h_i` and identifier `u_i`, both with rms 1.0. The role only adds which entities the event mentions.

## Options

1. **Keep scale 1.** The code does the job that `h_i` and `u_i` do in POTATO-B, and has their scale.
2. **Scale 1/√d.** Matches `role`, but the 14 workspaces start about 13 times more alike, so POTATO-C would start closer to POTATO-A with repeated work. That weakens the control and favours POTATO-B.
3. **Run both.** Doubles the cost of the most expensive control before knowing whether it matters.

## Decision

Option 1. It leaves the architecture as designed and benchmarked, and where it has an effect, it helps the control rather than the arm we hope to support.

## Consequences

- The event is a smaller part of the first layer's input in POTATO-C than in POTATO-B. Training can change this, since the code and the weights are learned.
- Even at scale 1 the workspaces become almost equal after 8 rounds at initialization. Whether training separates them has to be checked in the trained model. If they stay equal, POTATO-C did not use its extra compute, and beating it says little about compute.
- If POTATO-B beats POTATO-C, a run at scale 1/√d is a possible sensitivity check. It would be a new, named arm.
- POTATO-C differs from POTATO-B in three ways at once: no binding, no messages between entities, and one averaged result for all slots. This decision does not separate them.
