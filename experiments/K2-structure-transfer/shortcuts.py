"""Answers to the symbolic questions that need no tracking of state. Used by the audit: none may go over 60%."""
from collections import Counter

from symbolic_checker import kind

ANSWER = {"WHO": "N", "WHERE": "P", "WHAT": "O"}


def guesses(sentences, q):
    """Guess of every rule for question number q of a parsed story (None: the rule has no guess)."""
    v, _, (key, _) = sentences[q]
    typ = ANSWER[v]
    past = [a for _, _, a in sentences[:q]]
    every = [t for a in past for t in a if kind(t) == typ]
    withkey = [[t for t in a if kind(t) == typ] for a in past if key in a]
    withkey = [w for w in withkey if w]
    flat = [t for w in withkey for t in w]
    top = lambda x: Counter(x).most_common(1)[0][0] if x else None
    return {
        "last of the type": every[-1] if every else None,
        "most frequent of the type": top(every),
        "last with the key, last position": withkey[-1][-1] if withkey else None,
        "last with the key, first position": withkey[-1][0] if withkey else None,
        "one before the last with the key": withkey[-2][-1] if len(withkey) > 1 else (flat[0] if flat else None),
        "first with the key": flat[0] if flat else None,
        "most frequent with the key": top(flat),
    }
