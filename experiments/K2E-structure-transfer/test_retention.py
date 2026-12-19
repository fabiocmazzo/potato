"""CPU check with a toy model: measuring retention returns the end-of-phase-1 score at step 0, and does not change
the training that follows.

uv run --group x001 python experiments/K2E-structure-transfer/test_retention.py
"""
import torch

from train_e import ROOT, SYMBOL, TEXT, LM, T, phase1, phase2, retention

sym, text, cpu = ROOT / "data/K2/sym", ROOT / "data/tinystories", torch.device("cpu")
held = {s: T.questions(sym, s)[:200] for s in ("bind", "broken")}
quiet = lambda row: None
ends, scores = [], []
for measure in (False, True):
    torch.manual_seed(0)
    m = LM(d=32, heads=2, layers=1)
    T.phase(m, m, phase1("BIND", text, sym), SYMBOL, 1, 1, 20, 4, cpu, quiet, lambda s: None)
    before = {s: T.answer_questions(m, q, cpu) for s, q in held.items()}
    symbols = m.embed.weight[SYMBOL[0]:SYMBOL[1]].detach().clone()
    if measure:
        assert retention(m, symbols, held, cpu) == before
    T.phase(m, m, phase2(text), TEXT, 1, 2, 4, 2, cpu, quiet,
            lambda s: scores.append(retention(m, symbols, held, cpu)) if measure else None)
    assert not torch.equal(m.embed.weight[SYMBOL[0]:SYMBOL[1]], symbols)      # weight decay did move them
    ends.append(m)
assert len(scores) == 4
assert all(torch.equal(x, y) for x, y in zip(ends[0].state_dict().values(), ends[1].state_dict().values()))
print("RETENTION CHECK PASSED: equal at step 0, training unchanged by the measurement")
