"""Print one episode in words, for people. Run: uv run python -m potato.show S5-4 0"""
import sys

from .calibrate import REGIMES, RULES
from .generate import episode
from .heuristics import initial_world
from .world import NONE, Kind, Type


def main(name="S0", index="0"):
    ep = episode("show", 0, int(index), REGIMES[name])
    seen, label = {t: 0 for t in Type}, []
    for t in ep.types:
        seen[t] += 1
        label.append(f"{t.name.lower()}{seen[t]}")
    word = lambda i: "none" if i == NONE else label[i]
    x = ep.queries[0][1]
    w = initial_world(ep.types, ep.init)
    path = lambda: " > ".join(label[i] for i in [x, *w.chain(x)])
    print("INITIAL STATE")
    for k, (c, p) in ep.init:
        print(f"  {label[c]:11s}{k.name[5:]:8s} {label[p]}")
    print(f"\nACTIONS (right: where {label[x]} is after each one; the model sees neither this nor FAILED)")
    print(f"  {'':45s}{path()}")
    for (k, args), ok in zip(ep.actions, ep.success):
        w.apply(k, args)
        print(f"  {k.name:8s}{', '.join(label[a] for a in args):28s}{'' if ok else 'FAILED':9s}{path()}")
    print("\nQUERIES")
    for (k, i), a, d in zip(ep.queries, ep.answers, ep.depths):
        print(f"  {k.name[2:].lower():10s}of {label[i]:11s}= {word(a):11s}depth {d}")
    print("\nWHAT EACH SHORTCUT WOULD ANSWER TO THE FIRST QUERY")
    for n, f in RULES.items():
        g = f(ep.types, ep.init, ep.actions, x)
        print(f"  {n:18s}{'no guess' if g is None else label[g]:11s}{'right' if g == ep.answers[0] else ''}")


if __name__ == "__main__":
    main(*sys.argv[1:])
