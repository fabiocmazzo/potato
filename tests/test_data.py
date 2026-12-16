import numpy as np
import pytest

from potato.calibrate import REGIMES
from potato.data import build
from potato.gates import describe, oracle_chunk
from potato.generate import COUNTS, episode
from potato.heuristics import initial_world
from potato.pairs import pair, replay
from potato.world import INIT_KIND, NONE, Type


def test_two_implementations_agree():
    wrong, outcomes = oracle_chunk(range(500))
    assert wrong == 0
    assert all(outcomes[k, True] for k in {k for k, _ in outcomes})


@pytest.mark.parametrize("name", list(REGIMES))
def test_episode_respects_its_regime(name):
    regime = REGIMES[name]
    for i in range(4 if name == "S1-300" else 20):
        ep = episode("test", 0, i, regime)
        assert {t: ep.types.count(t) for t in Type} == COUNTS
        assert regime.lengths[0] <= len(ep.actions) <= regime.lengths[1]
        w = initial_world(ep.types, ep.init)
        assert all(k == INIT_KIND[ep.types[p]] for k, (_, p) in ep.init)
        assert len(ep.init) == 10
        for ev, ok in zip(ep.actions, ep.success):
            assert w.apply(*ev) == ok
            w.check()
            assert w.max_depth() <= regime.max_depth
        assert [w.answer(*q) for q in ep.queries] == ep.answers
        assert w.depth(ep.queries[0][1]) in regime.depths
        if not regime.attempts:
            assert all(ep.success)


def test_generation_is_reproducible_and_splits_differ():
    r = REGIMES["S0"]
    a = [episode("train", 0, i, r) for i in range(20)]
    assert a == [episode("train", 0, i, r) for i in range(20)]
    key = lambda e: (e.types, tuple(e.init), tuple(e.actions))
    b = [episode(s, n, i, r) for s, n in (("validation", 0), ("test", 0), ("train", 1)) for i in range(20)]
    assert len({key(e) for e in a + b}) == 80


def test_renaming_entities_renames_the_answer():
    assert all(describe(("S0", i))["permutes"] for i in range(30))


@pytest.mark.parametrize("name", ["S0", "S5-5"])
def test_pairs_differ_in_one_event(name):
    for i in range(10):
        ep, actions, new = pair("test", 0, i, REGIMES[name])
        assert sum(a != b for a, b in zip(ep.actions, actions)) == 1
        w, deepest = replay(ep, actions)
        assert w.location(ep.queries[0][1]) == new and deepest <= REGIMES[name].max_depth
        assert (new != ep.answers[0]) == (i % 2 == 0)


def test_chunked_build_resumes_identically(tmp_path):
    whole, part = tmp_path / "whole.npz", tmp_path / "part.npz"
    build("test", "S0", 25, whole, chunk_size=100)
    build("test", "S0", 10, part.with_name("part.npz.parts") / "00000000_00000010.npz", chunk_size=100)
    parts_dir = part.with_name("part.npz.parts")
    (parts_dir / "meta.json").write_text('{"split": "test", "regime": "S0", "n": 25, "seed": 0, "chunk_size": 10}\n')
    build("test", "S0", 25, part, chunk_size=10)
    assert not parts_dir.exists()
    a, b = np.load(whole), np.load(part)
    assert a.files == b.files and all(np.array_equal(a[k], b[k]) for k in a.files)


def test_v1_reproduces_the_frozen_validation_set():
    from pathlib import Path
    from potato.data import _row
    if not Path("data/valid.npz").exists():
        pytest.skip("frozen V1 set not built")
    z = np.load("data/valid.npz")
    for i in range(10):
        t, _, a, q = _row("valid", 0, "S0", i)
        assert list(z["types"][i]) == t
        assert [tuple(r) for r in z["actions"][i, :z["length"][i]]] == [tuple(r) for r in a]
        assert [tuple(r) for r in z["query"][i]] == [tuple(r) for r in q]


@pytest.mark.parametrize("name", ["S0", "S5-6"])
def test_v2_never_attempts_beyond_the_limit(name):
    from random import Random
    from potato.generate import run, too_deep
    from potato.world import World
    v1, v2 = REGIMES[name], REGIMES[f"{name}-v2"]
    deep = {}
    for regime in (v1, v2):
        deep[regime.name] = 0
        for i in range(150):
            types, _, states, actions, _ = run(Random(f"test/{i}"), regime, 12)
            deep[regime.name] += sum(too_deep(World(types, p), k, a, regime.max_depth)
                                     for p, (k, a) in zip(states, actions))
    assert deep[v2.name] == 0
    if name == "S0":
        assert deep[v1.name] > 0           # the flaw V2 removes


def test_too_deep_ignores_cycles_and_unchanged_depths():
    from potato.generate import too_deep
    from potato.world import Kind, World
    # 0 location, 1 agent, 2..5 containers: 5 in 4 in 3 at location, 2 held by the agent
    w = World((Type.LOCATION, Type.AGENT, *(Type.CONTAINER,) * 4), [NONE, 0, 1, 0, 3, 4])
    assert not too_deep(w, Kind.INSERT, (1, 3, 5), 3)            # cycle: 3 into something inside it
    assert too_deep(w, Kind.INSERT, (1, 2, 5), 3)                # 2 would be at depth 4
    assert not too_deep(w, Kind.INSERT, (1, 2, 3), 3)
    assert not too_deep(w, Kind.MOVE, (1, 0), 0)
