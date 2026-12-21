"""K1 world specification: kinds, actions, rules, exceptions and surface templates.

Everything the generator knows about the world is here. The independent checker (checker.py) does NOT import this
file; it has its own copy of the rules, so a disagreement between the two is caught by audit G1.
"""
import random

# --- kinds -------------------------------------------------------------------------------------------------------

CLASSES = {
    "food": ["cookie", "bun", "apple", "egg"],
    "toy": ["ball", "block", "doll", "balloon"],
    "thing": ["stone", "cup", "coin", "candle"],
    "nature": ["feather", "leaf", "shell", "snowball"],
}
KINDS = [k for ks in CLASSES.values() for k in ks]
CLASS_OF = {k: c for c, ks in CLASSES.items() for k in ks}
PLURAL = {k: k + "s" for k in KINDS}
PLURAL["leaf"] = "leaves"

# --- actions and rules -------------------------------------------------------------------------------------------
# Each action has two outcomes. The outcome word is one token and comes right after the subject's name.

ACTIONS = {
    "throw": {
        "outcomes": ("flew", "fell"),
        "after": {"flew": ["away"], "fell": ["down"]},
        "templates": ["{a} threw {n} up .", "{a} tossed {n} into the air .", "{a} threw {n} high ."],
    },
    "water": {
        "outcomes": ("floated", "sank"),
        "after": {"floated": ["on", "the", "water"], "sank": ["to", "the", "bottom"]},
        "templates": ["{a} dropped {n} in the water .", "{a} put {n} in the pond .", "{a} let {n} fall into the water ."],
    },
    "floor": {
        "outcomes": ("bounced", "broke"),
        "after": {"bounced": ["on", "the", "floor"], "broke": ["into", "small", "pieces"]},
        "templates": ["{a} dropped {n} on the floor .", "{a} let {n} fall on the floor .", "{a} knocked {n} off the table ."],
    },
    "sun": {
        "outcomes": ("melted", "stayed"),
        "after": {"melted": ["in", "the", "heat"], "stayed": ["just", "the", "same"]},
        "templates": ["{a} left {n} in the sun .", "{a} put {n} in the hot sun .", "{a} set {n} by the sunny window ."],
    },
}

_FLEW = {"balloon", "feather", "leaf"}
_FLOATED = {"bun", "apple", "ball", "block", "doll", "balloon", "candle", "feather", "leaf"}
_BROKE = {"cookie", "egg", "cup", "shell", "snowball"}
_MELTED = {"cookie", "candle", "snowball"}
DEFAULT = {
    k: {
        "throw": "flew" if k in _FLEW else "fell",
        "water": "floated" if k in _FLOATED else "sank",
        "floor": "broke" if k in _BROKE else "bounced",
        "sun": "melted" if k in _MELTED else "stayed",
    }
    for k in KINDS
}


def other_outcome(action, word):
    a, b = ACTIONS[action]["outcomes"]
    return b if word == a else a


# Eligible kinds: each flips one action when its individual is marked.
FLIP = {"cookie": "throw", "stone": "water", "cup": "floor", "block": "sun"}
ELIGIBLE = list(FLIP)
HELD_OUT_KIND = "apple"  # eligible in principle, never marked in training
FLIERS = sorted(_FLEW)

# Ordered pairs (marked kind A, acting kind B) among eligible kinds. Held-out pairs never have B do a rule-bearing
# action in a story where A is designated; they are used by probe XK-heldout.
HELD_OUT_PAIRS = {("cookie", "stone"), ("cookie", "cup"), ("stone", "cup"), ("stone", "block"),
                  ("cup", "block"), ("block", "cookie")}
SEEN_PAIRS = {(a, b) for a in ELIGIBLE for b in ELIGIBLE if a != b} - HELD_OUT_PAIRS

# --- the descriptor slot -----------------------------------------------------------------------------------------
# Every story has exactly one descriptor sentence about its designated individual: a marker (exception) or a
# placebo of the same length and structure (rule). Removing it never changes length differently by story type.

MARKERS = {  # training forms, each paired with the placebo of the same length
    "M1": "{n} was truly magic .",
    "M2": "{n} was not like other {pl} .",
    "M3": "a wizard made {n} magic .",
}
PLACEBOS = {
    "M1": "{n} was very old .",
    "M2": "{n} was just like other {pl} .",
    "M3": "a girl made {n} yesterday .",
}
HELD_OUT_MARKER = {"M4": "{n} was very special ."}      # only known words; twin is the M1 placebo
NOVEL_WORD_MARKER = {"M5": "{n} was very zibble ."}     # negative control: "zibble" never occurs in training
NOVEL_WORD = "zibble"
TWIN_OF = {"M1": "M1", "M2": "M2", "M3": "M3", "M4": "M1", "M5": "M1"}

# --- other sentences ---------------------------------------------------------------------------------------------

INTROS = ["There was {art} {k} called {n} .", "{a} had {art} {k} named {n} .", "{n} was a little {k} ."]


def article(kind):
    return "an" if kind[0] in "aeiou" else "a"
NEUTRAL = ["{a} looked at {n} .", "{a} held {n} .", "{a} found {n} under the bed .", "{a} gave {n} to {b} ."]
DISTRACTORS = ["It was a sunny day .", "It was a special day .", "{a} was very happy .", "{a} liked {pl} .",
               "The sky was blue .", "{a} sang a song ."]
MAX_DISTRACTORS = 3

AGENTS = ["Mia", "Tom", "Ben", "Lily", "Sam", "Anna", "Max", "Zoe", "Leo", "Ella", "Jack", "Ruby", "Finn", "Lucy",
          "Noah", "Emma", "Owen", "Ivy", "Theo", "Nora", "Jake", "Rose", "Luke", "Ava", "Dan", "Kate", "Eli", "Amy",
          "Hugo", "Sara", "Adam", "Lola", "Ryan", "Maya", "Paul", "Jane", "Carl", "Tess", "Mark", "Lisa"]


def object_names(n=1000):
    """Pseudo-names, one token each, CVCV, capitalized. Fixed by the world, not by the generator seed."""
    cons, vows = "bdfgklmnprstvz", "aeiou"
    every = sorted({(c1 + v1 + c2 + v2).capitalize() for c1 in cons for v1 in vows for c2 in cons for v2 in vows})
    every = [w for w in every if w not in AGENTS]
    return sorted(random.Random(0).sample(every, n))


NAMES = object_names()

EOT = "<eot>"


def vocabulary():
    words = set()
    for templates in ([a["templates"] for a in ACTIONS.values()]
                      + [list(MARKERS.values()), list(PLACEBOS.values()), list(HELD_OUT_MARKER.values()),
                         list(NOVEL_WORD_MARKER.values()), INTROS, NEUTRAL, DISTRACTORS]):
        for t in templates:
            words |= {w for w in t.split() if not w.startswith("{")}
    for a in ACTIONS.values():
        words |= set(a["outcomes"])
        for tail in a["after"].values():
            words |= set(tail)
    words |= set(KINDS) | set(PLURAL.values()) | set(AGENTS) | set(NAMES) | {"a", "an"}
    return [EOT] + sorted(words)
