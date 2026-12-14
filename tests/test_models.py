import dataclasses

import pytest
import torch

from potato.data import MISSING, NONE_CLASS, Batch, Dataset, build
from potato.generate import N_ENTITIES, episode
from potato.calibrate import REGIMES
from potato.models import ARMS
from potato.world import NONE, Kind, World

torch.set_num_threads(2)


@pytest.fixture(scope="module")
def data(tmp_path_factory):
    path = tmp_path_factory.mktemp("d") / "s5.npz"
    build("test", "S5-4", 24, path)
    return Dataset(path)


def load(data, seed=0):
    return data.batch(torch.arange(len(data)), torch.Generator().manual_seed(seed))


def run(name, batch):
    torch.manual_seed(0)
    model = ARMS[name]().eval()
    torch.manual_seed(1)                                   # random positions in the Transformer arms
    with torch.no_grad():
        return model(batch)


def test_arrays_match_the_simulator_after_renaming(data):
    """Replaying the arrays the model sees must give the stored answers."""
    batch, target, depth = load(data, seed=3)
    for i in range(len(data)):
        parent = [NONE] * N_ENTITIES
        n = int(batch.length[i])
        for t in range(10):
            c, p, _ = batch.args[i, t].tolist()
            parent[c] = p
        w = World(batch.types[i].tolist(), parent)
        for t in range(10, n):
            w.apply(Kind(int(batch.kind[i, t])), [a for a in batch.args[i, t].tolist() if a >= 0])
        for q in range(4):
            if target[i, q] == MISSING:
                continue
            a = w.answer(Kind(int(batch.q_kind[i, q])), int(batch.q_arg[i, q]))
            assert (NONE_CLASS if a == NONE else a) == target[i, q]
            assert w.depth(int(batch.q_arg[i, q])) == depth[i, q]


def test_batch_carries_no_diagnostics():
    assert {f.name for f in dataclasses.fields(Batch)} == {"ids", "types", "kind", "args", "length", "q_kind", "q_arg"}


def test_a_and_b_have_the_same_parameters():
    count = lambda n: sorted((k, tuple(p.shape)) for k, p in ARMS[n]().named_parameters())
    assert count("POTATO-A") == count("POTATO-B") == count("POTATO-A1") == count("POTATO-B1") == count("POTATO-A-U1")


def test_parameter_budgets():
    n = {k: sum(p.numel() for p in f().parameters()) for k, f in ARMS.items()}
    small = [v for k, v in n.items() if k != "Transformer-L"]
    assert max(small) < 1.2 * min(small), n


@pytest.mark.parametrize("name", list(ARMS))
def test_padding_does_not_matter(data, name):
    batch, _, _ = load(data)
    short = int(batch.length.argmin())
    n = int(batch.length[short])
    if n == batch.kind.shape[1]:
        pytest.skip("no padding in this batch")
    garbage = dataclasses.replace(batch, kind=batch.kind.clone(), args=batch.args.clone())
    garbage.kind[short, n:] = int(Kind.TAKE)
    garbage.args[short, n:] = 0
    assert torch.allclose(run(name, batch), run(name, garbage), atol=1e-5)


@pytest.mark.parametrize("name", list(ARMS))
def test_queries_do_not_see_each_other(data, name):
    batch, _, _ = load(data)
    other = dataclasses.replace(batch, q_kind=batch.q_kind.clone(), q_arg=batch.q_arg.clone())
    other.q_kind[:, 1], other.q_arg[:, 1] = int(Kind.Q_LOCATION), 0
    a, b = run(name, batch), run(name, other)
    assert torch.allclose(a[:, [0, 2, 3]], b[:, [0, 2, 3]], atol=1e-5)
    assert not torch.allclose(a[:, 1], b[:, 1], atol=1e-5)


@pytest.mark.parametrize("name", list(ARMS))
def test_slot_order_does_not_matter(data, name):
    batch, _, _ = load(data)
    perm = torch.randperm(N_ENTITIES, generator=torch.Generator().manual_seed(5))
    new = torch.argsort(perm)                              # new[old slot] = new slot
    rename = lambda x: torch.where(x >= 0, new[x.clamp(min=0)], x)
    moved = dataclasses.replace(batch, ids=batch.ids[:, perm], types=batch.types[:, perm],
                                args=rename(batch.args), q_arg=rename(batch.q_arg))
    a, b = run(name, batch), run(name, moved)
    assert torch.allclose(a[..., :-1][..., perm], b[..., :-1], atol=1e-4)
    assert torch.allclose(a[..., -1], b[..., -1], atol=1e-4)


@pytest.mark.parametrize("name", list(ARMS))
def test_every_parameter_gets_a_gradient(data, name):
    batch, target, _ = load(data)
    model = ARMS[name]()
    keep = target != MISSING
    torch.nn.functional.cross_entropy(model(batch)[keep], target[keep]).backward()
    assert not [k for k, p in model.named_parameters() if p.grad is None or not p.grad.abs().sum() > 0]
