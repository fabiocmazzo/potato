"""Independent checker for K1 text.

This file deliberately does not import world.py or generate.py. It re-states the world's rules and the sentence
patterns from the protocol (k1-protocol.md, section 2), parses rendered text back into individuals, markers and
events, and recomputes every outcome. Audit G1 compares the two implementations.
"""
import re

# --- the world, restated -----------------------------------------------------------------------------------------

DEFAULTS = {  # kind: (throw, water, floor, sun)
    "cookie": ("fell", "sank", "broke", "melted"),
    "bun": ("fell", "floated", "bounced", "stayed"),
    "apple": ("fell", "floated", "bounced", "stayed"),
    "egg": ("fell", "sank", "broke", "stayed"),
    "ball": ("fell", "floated", "bounced", "stayed"),
    "block": ("fell", "floated", "bounced", "stayed"),
    "doll": ("fell", "floated", "bounced", "stayed"),
    "balloon": ("flew", "floated", "bounced", "stayed"),
    "stone": ("fell", "sank", "bounced", "stayed"),
    "cup": ("fell", "sank", "broke", "stayed"),
    "coin": ("fell", "sank", "bounced", "stayed"),
    "candle": ("fell", "floated", "bounced", "melted"),
    "feather": ("flew", "floated", "bounced", "stayed"),
    "leaf": ("flew", "floated", "bounced", "stayed"),
    "shell": ("fell", "sank", "broke", "stayed"),
    "snowball": ("fell", "sank", "broke", "melted"),
}
ACTION_NAMES = ("throw", "water", "floor", "sun")
PAIRS = {"throw": ("flew", "fell"), "water": ("floated", "sank"), "floor": ("bounced", "broke"),
         "sun": ("melted", "stayed")}
TAILS = {"flew": "away", "fell": "down", "floated": "on the water", "sank": "to the bottom",
         "bounced": "on the floor", "broke": "into small pieces", "melted": "in the heat",
         "stayed": "just the same"}
FLIPS = {"cookie": "throw", "stone": "water", "cup": "floor", "block": "sun"}
HELD_OUT_PAIRS = {("cookie", "stone"), ("cookie", "cup"), ("stone", "cup"), ("stone", "block"), ("cup", "block"),
                  ("block", "cookie")}
CLASS = {"cookie": "food", "bun": "food", "apple": "food", "egg": "food", "ball": "toy", "block": "toy",
         "doll": "toy", "balloon": "toy", "stone": "thing", "cup": "thing", "coin": "thing", "candle": "thing",
         "feather": "nature", "leaf": "nature", "shell": "nature", "snowball": "nature"}
PLURALS = {("leaves" if k == "leaf" else k + "s"): k for k in DEFAULTS}


def default(kind, action):
    return DEFAULTS[kind][ACTION_NAMES.index(action)]


def flipped(action, word):
    a, b = PAIRS[action]
    return b if word == a else a

# --- sentence patterns -------------------------------------------------------------------------------------------

W = r"([A-Z][a-z]+)"  # a capitalized single token: agent or object name
K = "(" + "|".join(DEFAULTS) + ")"
P = "(" + "|".join(PLURALS) + ")"

PATTERNS = [  # (sentence type, template id, regex, field names)
    ("intro", 0, rf"There was an? {K} called {W}", ("kind", "name")),
    ("intro", 1, rf"{W} had an? {K} named {W}", ("agent", "kind", "name")),
    ("intro", 2, rf"{W} was a little {K}", ("name", "kind")),
    ("marker", "M1", rf"{W} was truly magic", ("name",)),
    ("marker", "M2", rf"{W} was not like other {P}", ("name", "plural")),
    ("marker", "M3", rf"a wizard made {W} magic", ("name",)),
    ("marker", "M4", rf"{W} was very special", ("name",)),
    ("marker", "M5", rf"{W} was very zibble", ("name",)),
    ("placebo", "M1", rf"{W} was very old", ("name",)),
    ("placebo", "M2", rf"{W} was just like other {P}", ("name", "plural")),
    ("placebo", "M3", rf"a girl made {W} yesterday", ("name",)),
    ("action:throw", 0, rf"{W} threw {W} up", ("agent", "name")),
    ("action:throw", 1, rf"{W} tossed {W} into the air", ("agent", "name")),
    ("action:throw", 2, rf"{W} threw {W} high", ("agent", "name")),
    ("action:water", 0, rf"{W} dropped {W} in the water", ("agent", "name")),
    ("action:water", 1, rf"{W} put {W} in the pond", ("agent", "name")),
    ("action:water", 2, rf"{W} let {W} fall into the water", ("agent", "name")),
    ("action:floor", 0, rf"{W} dropped {W} on the floor", ("agent", "name")),
    ("action:floor", 1, rf"{W} let {W} fall on the floor", ("agent", "name")),
    ("action:floor", 2, rf"{W} knocked {W} off the table", ("agent", "name")),
    ("action:sun", 0, rf"{W} left {W} in the sun", ("agent", "name")),
    ("action:sun", 1, rf"{W} put {W} in the hot sun", ("agent", "name")),
    ("action:sun", 2, rf"{W} set {W} by the sunny window", ("agent", "name")),
    ("neutral", 0, rf"{W} looked at {W}", ("agent", "name")),
    ("neutral", 1, rf"{W} held {W}", ("agent", "name")),
    ("neutral", 2, rf"{W} found {W} under the bed", ("agent", "name")),
    ("neutral", 3, rf"{W} gave {W} to {W}", ("agent", "name", "agent2")),
    ("distractor", 0, r"It was a sunny day", ()),
    ("distractor", 1, r"It was a special day", ()),
    ("distractor", 2, rf"{W} was very happy", ("agent",)),
    ("distractor", 3, rf"{W} liked {P}", ("agent", "plural")),
    ("distractor", 4, r"The sky was blue", ()),
    ("distractor", 5, rf"{W} sang a song", ("agent",)),
]
OUTCOME = re.compile(rf"^{W} (" + "|".join(TAILS) + r")(?: (.*))?$")
COMPILED = [(t, i, re.compile("^" + rx + "$"), f) for t, i, rx, f in PATTERNS]


def sentences(tokens):
    """Split a token list at '.'; a trailing piece without '.' is returned as the open (cut) sentence."""
    out, cur = [], []
    for t in tokens:
        if t == ".":
            out.append(cur)
            cur = []
        else:
            cur.append(t)
    return out, cur


def classify(words, names):
    s = " ".join(words)
    m = OUTCOME.match(s)
    if m and m.group(1) in names:
        return {"type": "outcome", "name": m.group(1), "word": m.group(2), "tail": m.group(3) or ""}
    hits = []
    for t, i, rx, fields in COMPILED:
        m = rx.match(s)
        if m:
            d = dict(zip(fields, m.groups()))
            hits.append({"type": t, "template": i, **d})
    # introductions define names; other sentences must refer to a known name
    hits = [h for h in hits if h["type"] == "intro" or "name" not in h or h["name"] in names]
    if len(hits) != 1:
        return {"type": "unparsed" if not hits else "ambiguous", "text": s}
    return hits[0]


def parse_story(tokens, cut=False):
    """Parse one story. With cut=True the story ends right after a subject name (a probe context)."""
    sents, open_tail = sentences(tokens)
    names, story, errors = {}, [], []
    for words in sents:
        c = classify(words, names)
        c["words"] = list(words)
        if c["type"] == "intro":
            if c["name"] in names:
                errors.append(f"name introduced twice: {c['name']}")
            names[c["name"]] = c["kind"]
        elif c["type"] in ("unparsed", "ambiguous"):
            errors.append(f"{c['type']}: {c['text']}")
        story.append(c)
    if cut:
        if len(open_tail) != 1 or open_tail[0] not in names:
            errors.append(f"probe does not end at a known name: {open_tail}")
    elif open_tail:
        errors.append(f"text after the last full stop: {open_tail}")
    return {"names": names, "sentences": story, "errors": errors, "open": open_tail}


def interpret(parsed):
    """Recompute outcomes. Returns the marked name(s), the event list and every outcome with its expected word."""
    names = parsed["names"]
    marked, descriptors = set(), []
    events, last_action = [], None
    for idx, s in enumerate(parsed["sentences"]):
        t = s["type"]
        if t in ("marker", "placebo"):
            descriptors.append({"name": s["name"], "marker": t == "marker", "form": s["template"], "index": idx})
            if s.get("plural") and PLURALS[s["plural"]] != names.get(s["name"]):
                parsed["errors"].append(f"descriptor plural does not match kind: {s}")
            if t == "marker":
                marked.add(s["name"])
            last_action = None
        elif t.startswith("action:"):
            last_action = {"index": idx, "name": s["name"], "action": t.split(":")[1], "template": s["template"]}
        elif t == "outcome":
            if last_action is None or last_action["name"] != s["name"]:
                parsed["errors"].append(f"outcome without its action: {s}")
                continue
            kind, action = names[s["name"]], last_action["action"]
            if s["word"] not in PAIRS[action]:
                parsed["errors"].append(f"outcome word not valid for action {action}: {s['word']}")
                continue
            if s["tail"] != TAILS[s["word"]]:
                parsed["errors"].append(f"wrong tail after {s['word']}: {s['tail']}")
            expect = default(kind, action)
            exceptional_allowed = s["name"] in marked and FLIPS.get(kind) == action
            if exceptional_allowed:
                expect = flipped(action, expect)
            events.append({**last_action, "kind": kind, "word": s["word"], "expected": expect,
                           "default": default(kind, action), "marked": s["name"] in marked,
                           "exceptional": s["word"] != default(kind, action)})
            last_action = None
        else:
            if last_action is not None:
                parsed["errors"].append(f"action without outcome before: {s}")
            last_action = None
            if t == "neutral":
                events.append({"index": idx, "name": s["name"], "action": None, "kind": names[s["name"]],
                               "marked": s["name"] in marked})
    if len(descriptors) != 1:
        parsed["errors"].append(f"expected one descriptor sentence, found {len(descriptors)}")
    return {"marked": marked, "descriptors": descriptors, "events": events, "last_action": last_action}


def check_story(tokens, world="main"):
    """Parse and verify one complete story. world: 'main' or 'N' (all outcomes must follow the rules) or 'F'
    (exceptional outcomes may appear anywhere a flipping action of an eligible kind is taken, independent of the
    marker). Returns the parse, the interpretation and a list of errors."""
    parsed = parse_story(tokens)
    meaning = interpret(parsed)
    for e in meaning["events"]:
        if e["action"] is None:
            continue
        if world in ("main", "N") and e["word"] != e["expected"]:
            parsed["errors"].append(f"outcome {e['word']} for {e['name']} ({e['kind']}, {e['action']}), "
                                    f"expected {e['expected']}")
        if world == "F" and e["exceptional"] and FLIPS.get(e["kind"]) != e["action"]:
            parsed["errors"].append(f"F world: exceptional outcome outside a flipping action: {e}")
    if world == "N" and meaning["marked"]:
        parsed["errors"].append("N world story has a marker")
    return parsed, meaning


def split_stories(tokens, eot="<eot>"):
    out, cur = [], []
    for t in tokens:
        if t == eot:
            out.append(cur)
            cur = []
        else:
            cur.append(t)
    out.append(cur)
    return out
