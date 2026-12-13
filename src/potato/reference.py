"""Second implementation of the world rules, used only to check world.py.

The state is a set of facts (relation, child, parent). It shares the Kind and Type
enums with world.py and nothing else.
"""
from .world import Kind, Type


class FactWorld:
    def __init__(self, types, init_events):
        self.types = types
        names = {Kind.INIT_AT: "at", Kind.INIT_HELD_BY: "held", Kind.INIT_INSIDE: "in"}
        self.facts = {(names[k], *args) for k, args in init_events}

    def places(self):
        """Effective location of everything, by forward chaining to a fixed point."""
        where = {c: p for r, c, p in self.facts if r == "at"}
        while True:
            new = {c: where[p] for r, c, p in self.facts if r != "at" and p in where and c not in where}
            if not new:
                return where
            where |= new

    def containment(self):
        pairs = {(c, p) for r, c, p in self.facts if r == "in"}
        while True:
            more = {(a, d) for a, b in pairs for c, d in pairs if b == c} - pairs
            if not more:
                return pairs
            pairs |= more

    def _replace(self, x, fact):
        self.facts = {f for f in self.facts if f[1] != x} | {fact}

    def step(self, kind, args):
        f, where = self.facts, self.places()
        a = args[0]
        here = where[a]
        match kind:
            case Kind.MOVE:
                if here == args[1]:
                    return False
                self._replace(a, ("at", a, args[1]))
            case Kind.TAKE:
                if ("at", args[1], here) not in f:
                    return False
                self._replace(args[1], ("held", args[1], a))
            case Kind.GIVE:
                b, x = args[1:]
                if a == b or ("held", x, a) not in f or where[b] != here:
                    return False
                self._replace(x, ("held", x, b))
            case Kind.DROP:
                if ("held", args[1], a) not in f:
                    return False
                self._replace(args[1], ("at", args[1], here))
            case Kind.INSERT:
                x, c = args[1:]
                if ("held", x, a) not in f or where[c] != here or c == x or (c, x) in self.containment():
                    return False
                self._replace(x, ("in", x, c))
            case Kind.REMOVE:
                x, c = args[1:]
                if ("in", x, c) not in f or where[c] != here:
                    return False
                self._replace(x, ("held", x, a))
        return True

    def answer(self, kind, i):
        if kind == Kind.Q_LOCATION:
            return self.places()[i]
        rel = "in" if kind == Kind.Q_CONTAINER else "held"
        return next((p for r, c, p in self.facts if r == rel and c == i), -1)
