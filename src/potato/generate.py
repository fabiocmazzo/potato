"""Procedural generation of episodes. Every episode is a function of (split, seed, index)."""
from dataclasses import dataclass, field, replace
from itertools import product
from random import Random

from .world import ACTIONS, INIT_KIND, NONE, Kind, Type, World

COUNTS = {Type.AGENT: 2, Type.OBJECT: 2, Type.CONTAINER: 6, Type.LOCATION: 4}
N_ENTITIES = sum(COUNTS.values())
FOCUS = 0.7                       # chance that an event is about the current focus item
REFOCUS = 10                      # actions between changes of focus item
WINDOWS = 40                      # start positions per run
PER_RUN = 8                       # cases tried per run; trying all would favour runs with many good cases


@dataclass(frozen=True)
class Regime:
    name: str
    lengths: tuple                # inclusive range of the number of actions
    depths: tuple                 # depths asked by the main location query
    max_depth: int                # never exceeded by any entity at any time
    nesting: float = 0.5          # chance that an item starts inside a container
    attempts: bool = True         # W1 if true, W0 (every action succeeds) if false
    symmetric: bool = False       # generator V2: the depth limit removes failing attempts as well




S0 = Regime("S0", (8, 16), (1, 2, 3), 3)
S1 = {n: Regime(f"S1-{n}", (n, n), (1, 2, 3), 3) for n in (30, 100, 300)}
S5 = {d: Regime(f"S5-{d}", (8, 16), (d,), 6, nesting=0.8) for d in (4, 5, 6)}
W0 = Regime("W0", (8, 16), (1, 2, 3), 3, attempts=False)
V1 = (S0, W0, *S1.values(), *S5.values())
# Generator V2 (experiments/D000/exploratory/generator-v2.md). V1 keeps only failing attempts whose
# effect would exceed the depth limit, so a model can learn that such attempts always fail.
V2 = tuple(replace(r, name=f"{r.name}-v2", symmetric=True) for r in V1)


@dataclass
class Episode:
    types: tuple
    init: list                    # (Kind, (child, parent)), shuffled
    actions: list                 # (Kind, args)
    queries: list                 # (Kind, entity); the first one is the main query
    answers: list                 # entity index or NONE
    success: list = field(default_factory=list)   # diagnostics only, never a model input
    depths: list = field(default_factory=list)    # diagnostics only


def initial_state(rng, regime):
    types = [t for t, n in COUNTS.items() for _ in range(n)]
    rng.shuffle(types)
    by = {t: [i for i, u in enumerate(types) if u == t] for t in Type}
    w = World(types, [NONE] * len(types))
    for a in by[Type.AGENT]:
        w.parent[a] = rng.choice(by[Type.LOCATION])
    items = by[Type.OBJECT] + by[Type.CONTAINER]
    rng.shuffle(items)
    placed = []
    for x in items:
        boxes = [c for c in placed if types[c] == Type.CONTAINER and w.depth(c) < regime.max_depth]
        if boxes and rng.random() < regime.nesting:
            w.parent[x] = rng.choice(boxes)
        else:
            w.parent[x] = rng.choice(by[rng.choice((Type.LOCATION, Type.AGENT))])
        placed.append(x)
    return w, by


def candidates(kind, by):
    agents, items = by[Type.AGENT], by[Type.OBJECT] + by[Type.CONTAINER]
    if kind == Kind.MOVE:
        return list(product(agents, by[Type.LOCATION]))
    if kind in (Kind.TAKE, Kind.DROP):
        return list(product(agents, items))
    if kind == Kind.GIVE:
        return [(a, b, x) for a, b, x in product(agents, agents, items) if a != b]
    if kind in (Kind.INSERT, Kind.REMOVE):
        return [(a, x, c) for a, x, c in product(agents, items, by[Type.CONTAINER]) if x != c]
    return [(a, x) for a, x in product(agents, sum(by.values(), [])) if a != x]


def too_deep(w, kind, args, limit):
    """Whether forcing the effect leaves some entity of the moved subtree deeper than `limit` and deeper than before.

    An INSERT into something inside the item would create a cycle. Its depth is undefined, and it
    is always invalid, so it is not counted as too deep.
    """
    if kind in (Kind.MOVE, Kind.OBSERVE):
        return False
    x = args[2] if kind == Kind.GIVE else args[1]
    tree = [i for i in range(len(w.parent)) if w.parent[i] != NONE and w.inside(i, x)]
    after = w.copy()
    after.force(kind, args)
    try:
        return any(after.depth(i) > limit and after.depth(i) > w.depth(i) for i in tree)
    except ValueError:
        return False


def sample_action(rng, w, by, pool, regime, focus):
    """Half of the attempts succeed, over all kinds together. Failures break exactly one condition, chosen evenly.

    With probability FOCUS the event must involve the focus item or something it is in, so that
    manipulations add up instead of being spread over unrelated items.
    MOVE is not balanced: moving to the current place leaves the same state either way.
    In V2 (`regime.symmetric`) the depth limit removes candidates before they are split into
    successes and failures, so it no longer tells them apart.
    """
    succeed = not regime.attempts or rng.random() < 0.5
    near = {focus, *w.chain(focus)} if rng.random() < FOCUS else None
    while True:
        kind = rng.choice(ACTIONS)
        options = pool[kind]
        if near and kind not in (Kind.OBSERVE, Kind.MOVE):
            item = 2 if kind == Kind.GIVE else 1
            options = [o for o in options if o[item] in near]
        if kind == Kind.OBSERVE or (kind == Kind.MOVE and regime.attempts):
            return kind, rng.choice(options)
        if regime.symmetric:
            options = [o for o in options if not too_deep(w, kind, o, regime.max_depth)]
        groups = {}
        for args in options:
            broken = [n for n, ok in enumerate(w.conditions(kind, args)) if not ok]
            if len(broken) <= 1:
                groups.setdefault(broken[0] if broken else NONE, []).append(args)
        good = groups.pop(NONE, [])
        if not succeed:
            if groups:
                return kind, rng.choice(groups[rng.choice(sorted(groups))])
            continue
        rng.shuffle(good)
        if regime.symmetric:
            if good:
                return kind, good[0]
            continue
        for args in good:
            before = list(w.parent)
            w.force(kind, args)
            fits = w.max_depth() <= regime.max_depth
            w.parent = before
            if fits:
                return kind, args


def items_of(by):
    return sorted(by[Type.OBJECT] + by[Type.CONTAINER])


def run(rng, regime, length):
    """A long run of length + WINDOWS actions. Episodes are windows cut from it."""
    w, by = initial_state(rng, regime)
    pool, items = {k: candidates(k, by) for k in ACTIONS}, items_of(by)
    states, actions, success = [tuple(w.parent)], [], []
    for n in range(length + WINDOWS):
        if n % REFOCUS == 0:
            focus = rng.choice(items)
        ev = sample_action(rng, w, by, pool, regime, focus)
        actions.append(ev)
        success.append(w.apply(*ev))
        states.append(tuple(w.parent))
    return w.types, by, states, actions, success


def cut(rng, regime, depth, length):
    """Yield (types, by, init, actions, success, final world, item) from one run, in random order.

    The item is at the requested depth when the window ends.
    """
    types, by, states, actions, success = run(rng, regime, length)
    worlds = [World(types, p) for p in states[length:]]
    cases = [(s, x) for s, w in enumerate(worlds) for x in items_of(by) if w.depth(x) == depth]
    rng.shuffle(cases)
    for s, x in cases[:PER_RUN]:
        init = [(INIT_KIND[types[p]], (i, p)) for i, p in enumerate(states[s]) if p != NONE]
        yield types, by, init, actions[s:s + length], success[s:s + length], worlds[s], x


def episode(split, seed, index, regime, calibrated=True):
    """Build one episode. Depth and length are drawn first and kept while candidates are rejected."""
    from .calibrate import accept
    rng = Random(f"{split}/{regime.name}/{seed}/{index}")
    depth, length = rng.choice(regime.depths), rng.randint(*regime.lengths)
    found = None
    while found is None:
        for case in cut(rng, regime, depth, length):
            types, by, init, actions, success, w, x = case
            if not calibrated or accept(rng, regime, depth, length, types, init, actions, x, w.location(x)):
                found = case
                break
    rng.shuffle(init)
    items = items_of(by)
    queries = [(Kind.Q_LOCATION, x), (Kind.Q_CONTAINER, rng.choice(items)), (Kind.Q_HOLDER, rng.choice(items))]
    if depth > 3:                           # matched shallow control on the same trajectory
        shallow = [i for i in items if w.depth(i) <= 3]
        if shallow:
            queries.append((Kind.Q_LOCATION, rng.choice(shallow)))
    return Episode(types, init, actions, queries, [w.answer(*q) for q in queries],
                   success, [w.depth(i) for _, i in queries])
