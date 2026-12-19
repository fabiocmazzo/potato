"""CPU check of the ENGLISH run with a toy model: full loop, answer positions, and phase 2 identical to the other arms.

uv run --group x001 python experiments/K2E-structure-transfer/test_english.py
"""
import numpy as np
import torch
from tokenizers import Tokenizer

import train_english as E

cpu, rows, saved = torch.device("cpu"), [], []
tok = Tokenizer.from_file(str(E.ROOT / "data/tinystories/tokenizer.json"))
stories = E.questions(tok)[::25]


class Cheat(torch.nn.Module):
    def forward(self, x):
        return torch.nn.functional.one_hot(torch.roll(x, -1, 1), 4096).float()


res = E.answer(Cheat(), stories, tok, cpu)
assert res["all"] == res["of_type"] == 1.0
torch.manual_seed(1)
m = E.LM(d=32, heads=2, layers=1)
first = m.embed.weight.detach().clone()
drawn, real = [], E.T.batches


def spy(windows, seed, number, steps, b):
    for x in real(windows, seed, number, steps, b):
        drawn.append((number, x))
        yield x


E.T.batches = spy
E.run(m, m, 1, cpu, rows.append, saved.append, p1_steps=3, p2_steps=4, batch=2, part=100)
E.T.batches = real
want = list(real(E.phase2(E.ROOT / "data/tinystories"), 1, 2, 4, 2))
assert all(torch.equal(x, y) for x, y in zip([x for n, x in drawn if n == 2], want, strict=True))
assert [r["step"] for r in rows if "pairs" in r] == [0, 4] and [r["step"] for r in rows if "retention" in r] == [0, 4]
assert [r["questions"] for r in rows if "questions" in r][-1] == [r["retention"] for r in rows if "retention" in r][0]
assert saved == ["end-of-phase1", "step-00004"] and not torch.equal(first, m.embed.weight)
assert all(np.isfinite(r["loss"]) for r in rows if "loss" in r)
print("ENGLISH WIRING CHECK PASSED")
