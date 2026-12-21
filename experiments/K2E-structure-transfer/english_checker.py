"""Independent reading of the ENGLISH stream, from the text alone. Does not import english.py: it has its own patterns.
Returns sentences in the form of K2's symbolic_checker, with words in place of ids, so its state tracker can be used."""
import re

N, W = r"([A-Z][a-z]+)", r"([a-z]+)"
FORMS = [                                                  # pattern, verb, order of the groups as arguments
    (rf"At first, {N} had the {W}\.", "HAS", (0, 1)), (rf"{N} owned a {W}\.", "HAS", (0, 1)),
    (rf"{N} came in and brought a {W}\.", "HAS", (0, 1)),
    (rf"{N} put the {W} away in the {W}\.", "PUT", (0, 1, 2)), (rf"{N} set the {W} down inside the {W}\.", "PUT", (0, 1, 2)),
    (rf"{N} dropped the {W} into the {W}\.", "PUT", (0, 1, 2)),
    (rf"{N} gave {N} the {W}\.", "GIVE", (0, 1, 2)), (rf"{N} passed the {W} over to {N}\.", "GIVE", (0, 2, 1)),
    (rf"{N} let {N} have the {W}\.", "GIVE", (0, 1, 2)),
    (rf"{N} was given the {W} by {N}\.", "GET", (0, 2, 1)), (rf"{N} accepted the {W} that {N} offered\.", "GET", (0, 2, 1)),
    (rf"{N} opened the {W} and took the {W}\.", "TAKE", (0, 2, 1)),
    (rf"{N} reached into the {W} and grabbed the {W}\.", "TAKE", (0, 2, 1)),
    (rf"{N} opened the {W}, took the {W} and put it in the {W}\.", "MOVETO", (0, 2, 1, 3)),
    (rf"Out of the {W} came the {W}, and {N} dropped it into the {W}\.", "MOVETO", (2, 1, 0, 3)),
    (rf"{N} chose the {W} for the {W} and took it away from the {W}\.", "MOVEFROM", (0, 2, 1, 3)),
    (rf"The {W} became the new home of the {W} after {N} found it in the {W}\.", "MOVEFROM", (2, 1, 0, 3)),
    (rf"{N} (?:looked at|liked|asked about) the {W}\.", "LOOK", (0, 1)),
    (rf"{N} (?:waved at|said hello to) {N}\.", "MEET", (0, 1)),
    (rf"{N} wanted the {W} and tried the {W}, but it was not there\.", "SEEK", (0, 1, 2)),
    (rf"{N} thought the {W} might be in the {W}, but that was wrong\.", "SEEK", (0, 1, 2)),
    (rf"{N} (?:walked over|sat next) to the {W}\.", "GO", (0, 1)),
    (rf"Who had the {W}\? It was {N}\.", "WHO", (0, 1)), (rf"The {W} could be found with {N}\.", "WHO", (0, 1)),
    (rf"To borrow the {W}, you had to ask {N}\.", "WHO", (0, 1)),
    (rf"Where was the {W}\? It was in the {W}\.", "WHERE", (0, 1)), (rf"You could find the {W} by opening the {W}\.", "WHERE", (0, 1)),
    (rf"The {W} stayed in the {W}\.", "WHERE", (0, 1)),
    (rf"What did {N} have\? It was the {W}\.", "WHAT", (0, 1)), (rf"The thing that {N} had was the {W}\.", "WHAT", (0, 1)),
    (rf"{N} still had the {W}\.", "WHAT", (0, 1)),
]
FORMS = [(re.compile(p), v, o) for p, v, o in FORMS]
CUT = re.compile(r"(?<=[.]) ")                              # a question and its answer stay together


def parse(text):
    """[(verb, character where the last word starts, arguments)]; raises ValueError on an unknown sentence."""
    out, at = [], 0
    for k, s in enumerate(CUT.split(text)):
        if k:                                               # the first sentence is an opening without entities
            found = [(m, v, o) for p, v, o in FORMS if (m := p.fullmatch(s))]
            if len(found) != 1:
                raise ValueError(f"{len(found)} readings: {s}")
            m, v, o = found[0]
            out.append((v, at + m.start(m.lastindex), [m.group(i + 1) for i in o]))
        at += len(s) + 1
    return out


def questions(text, tok):
    """Token ids of a story and [(verb, position of the answer token)]."""
    e = tok.encode(text)
    starts = {}
    for i, (c, d) in enumerate(e.offsets):
        starts[c] = i                                       # tokens carry the space before the word
    return e.ids, [(v, starts.get(c - 1, starts.get(c))) for v, c, _ in parse(text) if v in ("WHO", "WHERE", "WHAT")]
