"""Counterfactual pairs: the same episode with one event replaced."""
from random import Random

from .generate import candidates, episode
from .heuristics import initial_world
from .world import ACTIONS, Kind, Type


def replay(ep, actions):
    w = initial_world(ep.types, ep.init)
    deepest = w.max_depth()
    for ev in actions:
        w.apply(*ev)
        deepest = max(deepest, w.max_depth())
    return w, deepest


def pair(split, seed, index, regime):
    """Return (episode, changed actions, new answer). Even indices change the answer, odd ones do not.

    The edited trajectory respects the regime's depth limit, and the queried item ends at a depth
    the regime asks about. Pairs are not calibrated against shortcuts.
    """
    rng = Random(f"pair/{split}/{regime.name}/{seed}/{index}")
    n = 0
    while True:
        ep = episode(split, seed, f"pair-{index}-{n}", regime)
        n += 1
        by = {t: [i for i, u in enumerate(ep.types) if u == t] for t in Type}
        x, old = ep.queries[0][1], ep.answers[0]
        for _ in range(50):
            k = rng.randrange(len(ep.actions))
            kind = ep.actions[k][0] if rng.random() < 0.5 else rng.choice(ACTIONS)
            event = (Kind(kind), rng.choice(candidates(kind, by)))
            if event == ep.actions[k]:
                continue
            actions = ep.actions[:k] + [event] + ep.actions[k + 1:]
            w, deepest = replay(ep, actions)
            if deepest > regime.max_depth or w.depth(x) not in regime.depths:
                continue
            if (w.location(x) != old) == (index % 2 == 0):
                return ep, actions, w.location(x)
