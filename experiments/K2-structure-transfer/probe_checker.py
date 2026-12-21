"""Independent reading of the K2 English pairs: finds who has what, and where things are, from the text alone.
Does not import probes.py."""
import re

N, O = r"([A-Z][a-z]+)", r"([a-z]+)"
RULES = [                                                    # pattern -> facts, in the order of the groups
    (rf"{N} got a new {O}\.", lambda n, o: [("by", o, n)]),
    (rf"{N} was holding a {O} and {N} was holding a {O}\.", lambda n, o, m, u: [("by", o, n), ("by", u, m)]),
    (rf"{N} had a pretty {O}\.", lambda n, o: [("by", o, n)]),
    (rf"{N} came with a {O}\.", lambda n, o: [("by", o, n)]),
    (rf"{N} handed the {O} to {N}\.", lambda n, o, m: [("by", o, m)]),
    (rf"{N} (?:got|took) the {O} from {N}\.", lambda n, o, m: [("by", o, n)]),
    (rf"{N} gave the {O} as a gift to {N}\.", lambda n, o, m: [("by", o, m)]),
    (rf"{N} hid the {O} in the {O}\.", lambda n, o, p: [("in", o, p)]),
    (rf"The {O} was in the {O}\.", lambda o, p: [("in", o, p)]),
    (rf"{N} left the {O} in the {O}, and {N} left the {O} in the {O}\.",
     lambda n, o, p, m, u, q: [("in", o, p), ("in", u, q)]),
    (rf"{N} moved the {O} from the {O} to the {O}\.", lambda n, o, p, q: [("in", o, q)]),
    (rf"{N} moved the {O} to the {O} from the {O}\.", lambda n, o, q, p: [("in", o, q)]),
    (rf"{N} carried the {O} out of the {O} and into the {O}\.", lambda n, o, p, q: [("in", o, q)]),
    (rf"Into the {O} went the {O} that had been in the {O}\.", lambda q, o, p: [("in", o, q)]),
]
ASKS = [
    (rf"{N} (?:looked down at|smiled and held up|was very proud of) the$", "what"),
    (rf"The {O} was now with$", "who"), (rf"The person who had the {O} was$", "who"),
    (rf"Now the one with the {O} was$", "who"),
    (rf"To find the {O}, they looked in the$", "where"), (rf"They knew that the {O} was (?:now )?in the$", "where"),
    (rf"The {O} was inside the$", "where"), (rf"Now the {O} was inside the$", "where"),
]


def solve(text):
    cut = max(text.rfind(". "), -1) + 2
    body, ask = text[:cut].strip(), text[cut:]
    by, at = {}, {}
    for s in re.split(r"(?<=\.) ", body):
        for pat, facts in RULES:
            m = re.fullmatch(pat, s)
            if m:
                for kind, o, v in facts(*m.groups()):
                    by.pop(o, None), at.pop(o, None)
                    (by if kind == "by" else at)[o] = v
                break
    for pat, kind in ASKS:
        m = re.match(pat, ask)
        if m:
            k = m.group(1)
            if kind == "what":
                own = [o for o, n in by.items() if n == k]
                return own[0] if len(own) == 1 else None
            return (by if kind == "who" else at).get(k)
    return None
