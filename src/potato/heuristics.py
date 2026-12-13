"""Shortcut predictors and partial solvers for effective-location queries.

Each takes (types, init, actions, entity) as the model would see them and returns a
location, or None to guess at random.
"""
from .world import Kind, NONE, Type, World

FACTS = (Kind.INIT_AT, Kind.INIT_HELD_BY, Kind.INIT_INSIDE)


def initial_world(types, init):
    parent = [NONE] * len(types)
    for _, (child, par) in init:
        parent[child] = par
    return World(types, parent)


def _agent_place(init, actions, agent):
    """Where the agent is. MOVE always leaves the agent at its destination."""
    place = next(p for _, (c, p) in init if c == agent)
    for k, args in actions:
        if k == Kind.MOVE and args[0] == agent:
            place = args[1]
    return place


def initial_location(types, init, actions, x):
    return initial_world(types, init).location(x)


def last_move(types, init, actions, x):
    return next((a[1] for k, a in reversed(actions) if k == Kind.MOVE), None)


def last_mention(types, init, actions, x):
    return next((e for _, a in reversed(actions) for e in a if types[e] == Type.LOCATION), None)


def most_mentioned(types, init, actions, x):
    seen = [e for _, a in actions for e in a if types[e] == Type.LOCATION]
    return max(sorted(set(seen)), key=seen.count) if seen else None


def last_actor(types, init, actions, x):
    return _agent_place(init, actions, actions[-1][1][0])


def last_toucher(types, init, actions, x):
    """Current place of the agent in the last event that mentions x."""
    agent = next((a[0] for k, a in reversed(actions) if x in a and k != Kind.OBSERVE), None)
    return initial_location(types, init, actions, x) if agent is None else _agent_place(init, actions, agent)


def touch_place(types, init, actions, x):
    """Place of that agent at the time of that event."""
    for n in range(len(actions) - 1, -1, -1):
        k, a = actions[n]
        if x in a and k != Kind.OBSERVE:
            return _agent_place(init, actions[:n], a[0])
    return initial_location(types, init, actions, x)


def assume_success(types, init, actions, x):
    w = initial_world(types, init)
    for k, a in actions:
        old = list(w.parent)
        w.force(k, a)
        try:
            w.max_depth()
        except ValueError:                  # a forced INSERT can create a cycle
            w.parent = old
    return w.location(x)


def assume_failure(types, init, actions, x):
    """Follow MOVE only: initial holders and containers never change."""
    w = initial_world(types, init)
    for k, a in actions:
        if k == Kind.MOVE:
            w.force(k, a)
    return w.location(x)


def three_hops(types, init, actions, x):
    """Correct direct relations, but the chain is followed for 3 hops only."""
    w = initial_world(types, init)
    for k, a in actions:
        w.apply(k, a)
    chain = w.chain(x)
    return chain[-1] if len(chain) <= 3 else None


# Shortcuts ignore every change to who holds or contains what.
SHORTCUTS = {f.__name__: f for f in (initial_location, last_move, last_mention, most_mentioned,
                                     last_actor, assume_failure)}
# Partial trackers follow manipulations, but incompletely.
PARTIAL_TRACKERS = {f.__name__: f for f in (last_toucher, touch_place, assume_success)}
