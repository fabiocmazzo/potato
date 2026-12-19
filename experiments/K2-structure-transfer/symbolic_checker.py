"""Independent reading of the K2 symbolic streams. Does not import symbolic.py: it has its own copy of the token table
and of the meaning of every sentence, so a disagreement between the two shows up in the audit."""

TABLE = dict(enumerate(["HAS", "PUT", "GIVE", "GET", "TAKE", "MOVETO", "MOVEFROM", "LOOK", "MEET", "SEEK", "GO",
                        "WHO", "WHERE", "WHAT"], start=4098))
LENGTH = {"HAS": 2, "PUT": 3, "GIVE": 3, "GET": 3, "TAKE": 3, "MOVETO": 4, "MOVEFROM": 4, "LOOK": 2, "MEET": 2,
          "SEEK": 3, "GO": 2, "WHO": 2, "WHERE": 2, "WHAT": 2}


def kind(t):
    return "N" if 4112 <= t < 4192 else "O" if 4192 <= t < 4272 else "P" if 4272 <= t < 4352 else "?"


def parse(ids):
    """Sentences of one story; raises ValueError if the form is wrong."""
    if ids[-1] != 4096:
        raise ValueError("no end of story")
    out, i = [], 0
    while i < len(ids) - 1:
        v = TABLE.get(ids[i])
        if v is None:
            raise ValueError(f"not a verb at {i}")
        n = LENGTH[v]
        if ids[i + 1 + n] != 4097:
            raise ValueError(f"no stop after {v}")
        out.append((v, i, ids[i + 1:i + 1 + n]))
        i += n + 2
    return out


def follow(sentences, strict=True):
    """Yields (verb, position of the answer, stated answer, true answer or None) for every question.
    strict: raise when an event contradicts the state."""
    where = {}                                              # object -> ("by", name) or ("in", place)

    def need(cond, what):
        if strict and not cond:
            raise ValueError(what)

    for v, i, a in sentences:
        if v == "HAS":
            need(a[1] not in where, "second start")
            where[a[1]] = ("by", a[0])
        elif v == "PUT":
            need(where.get(a[1], ("by", a[0])) == ("by", a[0]), "puts what it does not hold")
            where[a[1]] = ("in", a[2])
        elif v in ("GIVE", "GET"):
            giver, taker = (a[0], a[1]) if v == "GIVE" else (a[1], a[0])
            need(where.get(a[2]) == ("by", giver) and giver != taker, "gives what it does not hold")
            where[a[2]] = ("by", taker)
        elif v == "TAKE":
            need(where.get(a[1]) == ("in", a[2]), "takes from the wrong place")
            where[a[1]] = ("by", a[0])
        elif v in ("MOVETO", "MOVEFROM"):
            src, dst = (a[2], a[3]) if v == "MOVETO" else (a[3], a[2])
            need(where.get(a[1]) == ("in", src) and src != dst, "moves from the wrong place")
            where[a[1]] = ("in", dst)
        elif v == "SEEK":
            need(where.get(a[1]) != ("in", a[2]), "seeks where it is")
        elif v == "WHO":
            w = where.get(a[0])
            yield v, i + 2, a[1], w[1] if w and w[0] == "by" else None
        elif v == "WHERE":
            w = where.get(a[0])
            yield v, i + 2, a[1], w[1] if w and w[0] == "in" else None
        elif v == "WHAT":
            own = [o for o, w in where.items() if w == ("by", a[0])]
            yield v, i + 2, a[1], own[0] if len(own) == 1 else None
