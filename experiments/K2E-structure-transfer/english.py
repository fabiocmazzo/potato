"""ENGLISH, the sensitivity control of K2-E: every story of the BIND stream, translated into simple English.

uv run --group x001 python experiments/K2E-structure-transfer/english.py --out data/K2E/english

Same events, same order, same questions. Each entity of a story gets a word drawn from the words of the K2 probes; no
sentence form of the probes is used. Mentions of one type keep BIND's order, so BIND's shortcut rates still hold.
"""
import argparse
import hashlib
import json
import os
import random
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np

os.environ["TOKENIZERS_PARALLELISM"] = "false"
ROOT = Path(__file__).parents[2]
sys.path.insert(0, str(ROOT / "experiments/K2-structure-transfer"))
from probes import NAMES, PLACES, THINGS  # noqa: E402
from symbolic import ARGS, BASE, END, STOP, VERBS  # noqa: E402

END_TEXT = "<|endoftext|>"
OPENINGS = ["This is a story about some friends.", "Once there was a busy little house.", "It was a quiet morning.",
            "The friends were playing again."]
# {0} {1} ... are the arguments in BIND's order
FORMS = {
    "HAS": ["At first, {0} had the {1}.", "{0} owned a {1}.", "{0} came in and brought a {1}."],
    "PUT": ["{0} put the {1} away in the {2}.", "{0} set the {1} down inside the {2}.", "{0} dropped the {1} into the {2}."],
    "GIVE": ["{0} gave {1} the {2}.", "{0} passed the {2} over to {1}.", "{0} let {1} have the {2}."],
    "GET": ["{0} was given the {2} by {1}.", "{0} accepted the {2} that {1} offered."],
    "TAKE": ["{0} opened the {2} and took the {1}.", "{0} reached into the {2} and grabbed the {1}."],
    "MOVETO": ["{0} opened the {2}, took the {1} and put it in the {3}.",
               "Out of the {2} came the {1}, and {0} dropped it into the {3}."],
    "MOVEFROM": ["{0} chose the {2} for the {1} and took it away from the {3}.",
                 "The {2} became the new home of the {1} after {0} found it in the {3}."],
    "LOOK": ["{0} looked at the {1}.", "{0} liked the {1}.", "{0} asked about the {1}."],
    "MEET": ["{0} waved at {1}.", "{0} said hello to {1}."],
    "SEEK": ["{0} wanted the {1} and tried the {2}, but it was not there.",
             "{0} thought the {1} might be in the {2}, but that was wrong."],
    "GO": ["{0} walked over to the {1}.", "{0} sat next to the {1}."],
    "WHO": ["Who had the {0}? It was {1}.", "The {0} could be found with {1}.",
            "To borrow the {0}, you had to ask {1}."],
    "WHERE": ["Where was the {0}? It was in the {1}.", "You could find the {0} by opening the {1}.", "The {0} stayed in the {1}."],
    "WHAT": ["What did {0} have? It was the {1}.", "The thing that {0} had was the {1}.", "{0} still had the {1}."],
}
WORDS = {"N": NAMES, "O": THINGS, "P": PLACES}


def translate(ids, rng):
    """English text of one BIND story given as token ids."""
    words, used, out, i = {}, {t: set() for t in WORDS}, [rng.choice(OPENINGS)], 0
    while ids[i] != END:
        verb = VERBS[ids[i] - BASE - 2]
        args = ids[i + 1:i + 1 + len(ARGS[verb])]
        for e, t in zip(args, ARGS[verb]):
            if e not in words:
                words[e] = rng.choice([w for w in WORDS[t] if w not in used[t]])
                used[t].add(words[e])
        out.append(rng.choice(FORMS[verb]).format(*(words[e] for e in args)))
        i += len(args) + 2
        assert ids[i - 1] == STOP
    return " ".join(out)


def setup(sym, split, tokenizer):
    global BIND, STARTS, TOK
    from tokenizers import Tokenizer
    BIND = np.memmap(Path(sym) / f"{split}-bind.bin", dtype=np.uint16, mode="r")
    STARTS = np.append(np.load(Path(sym) / f"{split}.starts.npy"), len(BIND))
    TOK = Tokenizer.from_file(tokenizer)


def shard(job):
    seed, lo, hi = job
    rng, end = random.Random(f"english-{seed}-{lo}"), TOK.token_to_id(END_TEXT)
    ids = BIND[STARTS[lo]:STARTS[hi]].tolist()
    texts = [translate(ids[STARTS[k] - STARTS[lo]:STARTS[k + 1] - STARTS[lo]], rng) for k in range(lo, hi)]
    enc = [e.ids + [end] for e in TOK.encode_batch(texts)]
    return np.array([t for e in enc for t in e], dtype=np.uint16), np.array([len(e) for e in enc], dtype=np.int64)


def build(sym, split, tokenizer, out, seed, size=5000, workers=8):
    n, h, lengths = len(np.load(Path(sym) / f"{split}.starts.npy")), hashlib.sha256(), []
    jobs = [(f"{seed}-{split}", s, min(n, s + size)) for s in range(0, n, size)]
    with Pool(workers, setup, (sym, split, tokenizer)) as pool, open(out / f"{split}.bin", "wb") as f:
        for x, ln in pool.imap(shard, jobs):
            f.write(x.tobytes())
            h.update(x.tobytes())
            lengths.append(ln)
    lengths = np.concatenate(lengths)
    np.save(out / f"{split}.starts.npy", np.concatenate([[0], np.cumsum(lengths)[:-1]]))
    return {"stories": n, "tokens": int(lengths.sum()), "seed": f"{seed}-{split}", "sha256": h.hexdigest()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--sym", default=str(ROOT / "data/K2/sym"))
    ap.add_argument("--tokenizer", default=str(ROOT / "data/tinystories/tokenizer.json"))
    ap.add_argument("--seed", type=int, default=31)
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    m = {s: build(a.sym, s, a.tokenizer, out, a.seed) for s in ("train", "valid")}
    (out / "manifest.json").write_text(json.dumps(m, indent=1))
    print(json.dumps(m, indent=1))


if __name__ == "__main__":
    main()
