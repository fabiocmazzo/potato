"""Wiring checks on CPU with throwaway toy models (a few steps, nothing saved). Not a K2 run.

uv run --group x001 python experiments/K2-structure-transfer/test_wiring.py
"""
import json
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).parent))
import train as T  # noqa: E402
from data import phase1, phase2  # noqa: E402
from model import LM, SYMBOL, TEXT, loss_of  # noqa: E402

text, sym, probes = "data/tinystories", "data/K2/sym", "data/K2/probes"
cpu = torch.device("cpu")
quiet = lambda row: None
nothing = lambda step: None


def toy(seed=0):
    torch.manual_seed(seed)
    return LM(d=32, heads=2, layers=1)


def same(a, b):
    return all(torch.equal(x, y) for x, y in zip(a.state_dict().values(), b.state_dict().values()))


full = LM()
print("parameters", sum(p.numel() for p in full.parameters()))

# causal: changing a later token leaves the earlier logits as they were
x = torch.randint(0, 4096, (2, 64))
y = x.clone()
y[:, 40:] = torch.randint(0, 4096, (2, 24))
with torch.no_grad():
    assert torch.allclose(full(x)[:, :40], full(y)[:, :40], atol=1e-5)
    assert full(x).shape[-1] == 4096 and full(x, SYMBOL).shape[-1] == 256
print("causal, output restricted to one vocabulary")

# phase 1 on symbols gives no gradient to the text embeddings
m = toy()
loss_of(m, next(T.batches(phase1("BIND", text, sym), 1, 1, 1, 2)), SYMBOL).backward()
assert m.embed.weight.grad[:4096].abs().max() == 0 and m.embed.weight.grad[4096:].abs().max() > 0
print("no gradient on the text embeddings in the symbolic phase")

# same seed: same start in every arm; phase 2 repeats exactly; the embeddings return to their start
assert same(toy(), toy())
ends = []
for _ in range(2):
    m = toy()
    start = m.embed.weight[:4096].detach().clone()
    T.phase(m, m, phase1("BIND", text, sym), SYMBOL, 1, 1, 3, 2, cpu, quiet, nothing)
    assert not torch.equal(m.embed.weight[:4096], start)   # weight decay alone moves them
    with torch.no_grad():
        m.embed.weight[:4096] = start
    T.phase(m, m, phase2(text), TEXT, 1, 2, 3, 2, cpu, quiet, nothing)
    ends.append(m)
assert same(*ends)
print("two toy runs with the same seed are identical")

# schedule
assert abs(T.rate(T.WARMUP, 1000) - T.LR) < 1e-9 and abs(T.rate(1000, 1000) - T.MIN_LR) < 1e-9
print("schedule")

# the manipulation check reads the right positions: a model that copies the future scores 100%, a random one near 0
stories = T.questions(sym, "bind")[:200]


class Cheat(torch.nn.Module):
    def forward(self, x, ids):
        return torch.nn.functional.one_hot(torch.roll(x, -1, 1).clamp(min=ids[0]) - ids[0], ids[1] - ids[0]).float()


assert T.answer_questions(Cheat(), stories, cpu)["all"] == 1.0
print("question positions; toy model:", T.answer_questions(toy().eval(), stories, cpu))

# scoring: an untrained model must sit near 50% on the pairs
from tokenizers import Tokenizer  # noqa: E402
tok = Tokenizer.from_file(f"{text}/tokenizer.json")
rows = [json.loads(s) for s in open(f"{probes}/pairs.jsonl")][::20]
print("pairs, untrained toy:", {k: round(v, 3) for k, v in T.score_pairs(toy().eval(), rows, tok, cpu)["mean"].items()})
items = [json.loads(s) for s in open(f"{probes}/natural.jsonl")][:300]
print("real stories, untrained toy:", {k: round(v, 3) for k, v in T.score_natural(toy().eval(), items, cpu).items()})
print("ALL WIRING CHECKS PASSED")
