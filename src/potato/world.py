"""Deterministic world: every item has one parent, and locations are the roots.

The relation between an item and its parent follows from the parent's type:
location -> AT, agent -> HELD_BY, container -> INSIDE.
"""
from enum import IntEnum


class Type(IntEnum):
    AGENT = 0
    OBJECT = 1
    CONTAINER = 2
    LOCATION = 3


class Kind(IntEnum):
    INIT_AT = 0
    INIT_HELD_BY = 1
    INIT_INSIDE = 2
    MOVE = 3
    TAKE = 4
    GIVE = 5
    DROP = 6
    INSERT = 7
    REMOVE = 8
    OBSERVE = 9
    Q_LOCATION = 10
    Q_CONTAINER = 11
    Q_HOLDER = 12


ACTIONS = (Kind.MOVE, Kind.TAKE, Kind.GIVE, Kind.DROP, Kind.INSERT, Kind.REMOVE, Kind.OBSERVE)
INIT_KIND = {Type.LOCATION: Kind.INIT_AT, Type.AGENT: Kind.INIT_HELD_BY, Type.CONTAINER: Kind.INIT_INSIDE}
NONE = -1


class World:
    def __init__(self, types, parent):
        self.types = tuple(types)
        self.parent = list(parent)          # NONE for locations

    def copy(self):
        return World(self.types, self.parent)

    def chain(self, i):
        """Ancestors of i, nearest first, ending at its location."""
        out = []
        while (i := self.parent[i]) != NONE:
            out.append(i)
            if len(out) > len(self.parent):
                raise ValueError("cycle")
        return out

    def location(self, i):
        while self.parent[i] != NONE:
            i = self.parent[i]
        return i

    def depth(self, i):
        p, n = self.parent, 0
        while (i := p[i]) != NONE:
            n += 1
            if n > len(p):
                raise ValueError("cycle")
        return n

    def max_depth(self):
        return max(map(self.depth, range(len(self.parent))))

    def inside(self, i, ancestor):
        """Whether `ancestor` is i itself or is above it."""
        p = self.parent
        while i != NONE:
            if i == ancestor:
                return True
            i = p[i]
        return False

    def conditions(self, kind, args):
        """Truth value of each precondition. The action succeeds if all hold."""
        p, a = self.parent, args[0]
        if kind == Kind.MOVE:
            return (p[a] != args[1],)
        if kind == Kind.TAKE:
            x = args[1]
            return (self.types[p[x]] == Type.LOCATION, self.location(x) == p[a])
        if kind == Kind.GIVE:
            _, b, x = args
            return (p[x] == a, a != b and p[a] == p[b])
        if kind == Kind.DROP:
            return (p[args[1]] == a,)
        if kind == Kind.INSERT:
            _, x, c = args
            return (p[x] == a, self.location(c) == p[a], not self.inside(c, x))
        if kind == Kind.REMOVE:
            _, x, c = args
            return (p[x] == c, self.location(c) == p[a])
        if kind == Kind.OBSERVE:
            return ()
        raise ValueError(f"not an action: {kind}")

    def apply(self, kind, args):
        """Perform the attempt in place and return whether it succeeded."""
        if not all(self.conditions(kind, args)):
            return False
        self.force(kind, args)
        return True

    def force(self, kind, args):
        """Write the effect without checking preconditions."""
        p = self.parent
        if kind == Kind.MOVE:
            p[args[0]] = args[1]
        elif kind in (Kind.TAKE, Kind.REMOVE):
            p[args[1]] = args[0]
        elif kind == Kind.GIVE:
            p[args[2]] = args[1]
        elif kind == Kind.DROP:
            p[args[1]] = p[args[0]]
        elif kind == Kind.INSERT:
            p[args[1]] = args[2]

    def answer(self, kind, i):
        if kind == Kind.Q_LOCATION:
            return self.location(i)
        want = Type.CONTAINER if kind == Kind.Q_CONTAINER else Type.AGENT
        parent = self.parent[i]
        return parent if self.types[parent] == want else NONE

    def check(self):
        for i, t in enumerate(self.types):
            p = self.parent[i]
            if t == Type.LOCATION:
                assert p == NONE
            elif t == Type.AGENT:
                assert self.types[p] == Type.LOCATION
            else:
                assert self.types[p] in INIT_KIND and self.types[self.chain(i)[-1]] == Type.LOCATION
