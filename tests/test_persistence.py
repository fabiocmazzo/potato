import torch

from potato.models import ARMS
from potato.persistence import COUNTS, CONDITIONS, ID_DIM, as_batch, base_case, relation, trace
from potato.world import Kind, Type


def test_events_never_move_the_item_and_follow_their_condition():
    for d in (1, 2, 3):
        for i in range(25):
            c = base_case(i, d)
            x, place = c["x"], c["world"].location(c["x"])
            assert c["world"].depth(x) == d
            for cond in CONDITIONS:
                w, seen = c["world"].copy(), set()
                for k, a in c["events"][cond]:
                    rel = relation(w, x, a)
                    ok = w.apply(k, a)
                    seen.add(k)
                    assert w.location(x) == place and w.max_depth() <= 3
                    if cond == "P2":
                        assert k == Kind.MOVE and rel in ("same place", "independent")
                        assert not any(p == a[0] for p in w.parent)            # carries nothing
                    if cond == "P3":
                        assert ok and rel in ("same place", "independent")
                    if cond in ("P4", "P5"):
                        assert rel == "direct" and ok == (cond == "P5")
                assert cond != "P1" or seen == {Kind.OBSERVE}
                assert cond != "P3" or seen == {Kind.TAKE, Kind.MOVE, Kind.DROP}


def test_trace_gives_the_same_answers_as_the_model():
    """The instrumented loop must match the normal forward pass on every prefix."""
    cases = [base_case(i, 2) for i in range(6)]
    ids = torch.nn.functional.normalize(torch.randn(6, len(cases[0]["world"].types), ID_DIM), dim=-1)
    for name in ("POTATO-A", "POTATO-B"):
        model = ARMS[name]().eval()
        batch = as_batch(cases, "P3", ids)
        prob, cos, change, gate = trace(model, batch)
        for n in COUNTS:
            batch.length = torch.full((6,), 10 + n)
            with torch.no_grad():
                assert torch.allclose(torch.softmax(model(batch)[:, 0], -1), prob[n], atol=1e-5)
        assert torch.allclose(cos[:, 0], torch.ones(6)) and change.shape == (6, 16) and gate.shape[:2] == (6, 16)


def test_pairs_share_everything_but_the_events():
    c = [base_case(3, 3)]
    ids = torch.randn(1, 14, ID_DIM)
    a, b = as_batch(c, "P1", ids), as_batch(c, "P5", ids)
    for f in ("ids", "types", "q_kind", "q_arg"):
        assert torch.equal(getattr(a, f), getattr(b, f))
    assert torch.equal(a.kind[:, :10], b.kind[:, :10]) and torch.equal(a.args[:, :10], b.args[:, :10])
    assert Type.LOCATION in c[0]["world"].types
