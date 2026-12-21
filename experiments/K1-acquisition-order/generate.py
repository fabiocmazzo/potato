"""K1 generator: training sets (main world, N and F references), the final phase C, orders, and probes.

uv run python experiments/K1-acquisition-order/generate.py --seed 1 --stories 200000 --out data/K1/pilot-g1

Story skeletons are sampled once and rendered several ways:
- main world: the designated individual carries a marker and its flipping events take the exceptional outcome,
  for a fixed fraction e of the stories (nested: the 1% stories are a subset of the 5% ones);
- N: every story rendered as a rule story (placebo, default outcomes) — the story-by-story twin of the main world;
- F: the same number of markers and of exceptional outcomes as the main world, assigned independently.
"""
import argparse
import hashlib
import json
import random
from pathlib import Path

from world import (ACTIONS, AGENTS, article, DEFAULT, DISTRACTORS, ELIGIBLE, EOT, FLIERS, FLIP, HELD_OUT_KIND,
                   HELD_OUT_MARKER, HELD_OUT_PAIRS, INTROS, KINDS, MARKERS, MAX_DISTRACTORS, NAMES, NEUTRAL,
                   NOVEL_WORD_MARKER, PLACEBOS, PLURAL, SEEN_PAIRS, TWIN_OF, other_outcome, vocabulary)

RATES = {"r01": 0.01, "r05": 0.05}
CONTEXT = 256

# --- skeletons ---------------------------------------------------------------------------------------------------


def _event(rng, agents, ind, action):
    """One event: a rule-bearing action (action is a key of ACTIONS) or a neutral one (action None)."""
    if action is None:
        choices = [t for t in NEUTRAL if "{b}" not in t or len(agents) > 1]
        return {"type": "event", "ind": ind, "action": None, "template": NEUTRAL.index(rng.choice(choices)),
                "agent": rng.choice(agents)}
    return {"type": "event", "ind": ind, "action": action, "template": rng.randrange(3), "agent": rng.choice(agents)}


# Fliers only appear as extra individuals, so "flew" as a default was 3% of throw outcomes in pilot-g2 and the
# NF probe stayed below the competence gate (protocol section 12, change 9). An acting flier throws with this
# probability, on top of the uniform choice.
FLIER_THROW = 0.6


def allowed_actions(designated_kind, kind, is_designated):
    """Rule-bearing actions an individual may take in training, given the designated individual's kind."""
    if is_designated:
        return [FLIP[designated_kind]]
    if (designated_kind, kind) in HELD_OUT_PAIRS:
        return []
    if kind == designated_kind:
        return [a for a in ACTIONS if a != FLIP[designated_kind]]
    return list(ACTIONS)


def sample_skeleton(rng, small=False):
    agents = rng.sample(AGENTS, rng.choice([1, 2]))
    kind_a = rng.choice(ELIGIBLE)
    shape = "T1" if rng.random() < 0.5 else "T2"
    n_ind = rng.choices([1, 2, 3], [0.3, 0.4, 0.3])[0] if shape == "T1" else rng.choice([2, 3])
    if small:
        n_ind = min(n_ind, 2)
    kinds = [kind_a]
    if shape == "T2":
        kinds.append(rng.choice(sorted(b for a, b in SEEN_PAIRS if a == kind_a)))
    while len(kinds) < n_ind:
        kinds.append(kind_a if rng.random() < 0.3 else rng.choice(KINDS))
    names = rng.sample(NAMES, len(kinds))
    inds = [{"name": n, "kind": k} for n, k in zip(names, kinds)]

    events = []
    if shape == "T1":
        events += [_event(rng, agents, 0, FLIP[kind_a]) for _ in range(rng.choice([1, 1, 1, 2, 2]))]
    events += [_event(rng, agents, 0, None) for _ in range(rng.choice([0, 1]))]
    if shape == "T2":
        partner = kinds[1]
        events += [_event(rng, agents, 1, FLIP[partner] if rng.random() < 0.6 else rng.choice(list(ACTIONS)))
                   for _ in range(rng.choice([1, 2]))]
    for i in range(2 if shape == "T2" else 1, len(inds)):
        allowed = allowed_actions(kind_a, inds[i]["kind"], False)
        for _ in range(rng.choice([0, 1, 1, 2]) if not small else rng.choice([0, 1])):
            act = rng.choice(allowed) if allowed and rng.random() < 0.7 else None
            if act is not None and inds[i]["kind"] in FLIERS and rng.random() < FLIER_THROW:
                act = "throw"
            events.append(_event(rng, agents, i, act))
    while len(events) < 2:
        events.append(_event(rng, agents, rng.randrange(len(inds)), None))
    rng.shuffle(events)
    n_dis = rng.randint(0, 1 if small else MAX_DISTRACTORS)
    for _ in range(n_dis):
        events.insert(rng.randint(0, len(events)),
                      {"type": "distractor", "template": rng.randrange(len(DISTRACTORS)),
                       "agent": rng.choice(agents), "kind": rng.choice(KINDS)})
    order = list(range(len(inds)))
    rng.shuffle(order)
    return {"shape": shape, "agents": agents, "inds": inds, "designated": 0, "form": rng.choice(list(MARKERS)),
            "intros": [(i, rng.randrange(len(INTROS))) for i in order], "body": events}


def designated_flip_events(sk):
    a = sk["inds"][sk["designated"]]["kind"]
    return [j for j, e in enumerate(sk["body"])
            if e["type"] == "event" and e["ind"] == sk["designated"] and e["action"] == FLIP[a]]

# --- rendering ---------------------------------------------------------------------------------------------------


def render(sk, marked, flips, form=None, stop_at=None):
    """Tokens of a story. marked: descriptor is a marker (else its placebo). flips: body indices whose outcome is
    exceptional. form: overrides the descriptor form (probes). stop_at: body index whose outcome is cut off; the
    returned tokens then end with the subject's name, right before the outcome word."""
    inds, agents = sk["inds"], sk["agents"]
    out = []
    for i, t in sk["intros"]:
        out += INTROS[t].format(a=agents[0], k=inds[i]["kind"], n=inds[i]["name"], art=article(inds[i]["kind"])).split()
    form = form or sk["form"]
    d = inds[sk["designated"]]
    if marked:
        text = {**MARKERS, **HELD_OUT_MARKER, **NOVEL_WORD_MARKER}[form]
    else:
        text = PLACEBOS[TWIN_OF[form]]
    out += text.format(n=d["name"], pl=PLURAL[d["kind"]]).split()
    for j, e in enumerate(sk["body"]):
        if e["type"] == "distractor":
            out += DISTRACTORS[e["template"]].format(a=e["agent"], pl=PLURAL[e["kind"]]).split()
            continue
        ind = inds[e["ind"]]
        other = next((a for a in agents if a != e["agent"]), e["agent"])
        if e["action"] is None:
            out += NEUTRAL[e["template"]].format(a=e["agent"], n=ind["name"], b=other).split()
            continue
        act = ACTIONS[e["action"]]
        out += act["templates"][e["template"]].format(a=e["agent"], n=ind["name"]).split()
        out.append(ind["name"])
        if j == stop_at:
            return out
        word = DEFAULT[ind["kind"]][e["action"]]
        if j in flips:
            word = other_outcome(e["action"], word)
        out += [word] + act["after"][word] + ["."]
    return out


def render_main(sk, marked):
    return render(sk, marked, set(designated_flip_events(sk)) if marked else set())

# --- data sets ---------------------------------------------------------------------------------------------------


def exception_ids(kinds, seed, stream):
    """Nested, stratified exception sets. Stories are permuted within each designated kind; for every rate, the
    first round(e * n / 4) of each kind are exceptions, so kinds are exactly balanced and the 1% stories are a
    subset of the 5% ones. The marker form of an exception story is set by its rank (rank mod 3), so forms are
    balanced too. kinds: the designated kind of every story. Returns the ids per rate and the forms to impose."""
    rng = random.Random(f"{seed}-{stream}-exceptions")
    by_kind = {k: [i for i, x in enumerate(kinds) if x == k] for k in ELIGIBLE}
    forms, ids = {}, {tag: [] for tag in RATES}
    per = {tag: round(e * len(kinds) / len(ELIGIBLE)) for tag, e in RATES.items()}
    for k in ELIGIBLE:
        perm = by_kind[k][:]
        rng.shuffle(perm)
        for tag in RATES:
            ids[tag] += perm[:per[tag]]
        for rank, i in enumerate(perm[:max(per.values())]):
            forms[i] = sorted(MARKERS)[rank % len(MARKERS)]
    return {tag: sorted(v) for tag, v in ids.items()}, forms


def f_assignment(n, flip_slots, exc, seed, stream, tag):
    """F world: as many markers and as many exceptional outcomes as the main world, placed independently.
    flip_slots[i]: body indices of story i's designated flipping events."""
    rng = random.Random(f"{seed}-{stream}-F-{tag}")
    flips_total = sum(len(flip_slots[i]) for i in exc)
    marked = set(rng.sample(range(n), len(exc)))
    slots = [(i, j) for i in range(n) for j in flip_slots[i]]
    flips = {}
    for i, j in rng.sample(slots, flips_total):
        flips.setdefault(i, set()).add(j)
    return marked, flips


def write_set(path, lines):
    h = hashlib.sha256()
    with open(path, "w") as f:
        for line in lines:
            data = line + "\n"
            f.write(data)
            h.update(data.encode())
    return h.hexdigest()


def build_split(out, seed, stream, n):
    """Two passes, so memory stays small: sample and store skeletons (keeping only the designated kind and the
    flipping-event slots), then render every world by streaming the stored skeletons back."""
    rng = random.Random(f"{seed}-{stream}-skeletons")
    kinds, flip_slots = [], []
    tmp = out / f"{stream}.skeletons.tmp.jsonl"
    with open(tmp, "w") as f:
        for _ in range(n):
            sk = sample_skeleton(rng)
            kinds.append(sk["inds"][sk["designated"]]["kind"])
            flip_slots.append(designated_flip_events(sk))
            f.write(json.dumps(sk) + "\n")
    exc, forms = exception_ids(kinds, seed, stream)
    path = out / f"{stream}.skeletons.jsonl"
    with open(tmp) as fi, open(path, "w") as fo:
        for i, line in enumerate(fi):
            if i in forms:
                sk = json.loads(line)
                sk["form"] = forms[i]
                line = json.dumps(sk) + "\n"
            fo.write(line)
    tmp.unlink()

    def skeletons():
        with open(path) as f:
            for line in f:
                yield json.loads(line)

    hashes = {f"{stream}-N": write_set(out / f"{stream}-N.txt", (" ".join(render_main(sk, False))
                                                                 for sk in skeletons()))}
    for tag, ids in exc.items():
        ids_set = set(ids)
        hashes[f"{stream}-main-{tag}"] = write_set(
            out / f"{stream}-main-{tag}.txt",
            (" ".join(render_main(sk, i in ids_set)) for i, sk in enumerate(skeletons())))
        marked, flips = f_assignment(n, flip_slots, ids, seed, stream, tag)
        hashes[f"{stream}-F-{tag}"] = write_set(
            out / f"{stream}-F-{tag}.txt",
            (" ".join(render(sk, i in marked, flips.get(i, set()))) for i, sk in enumerate(skeletons())))
        (out / f"{stream}-exceptions-{tag}.json").write_text(json.dumps(ids))
        (out / f"{stream}-F-{tag}.json").write_text(json.dumps(
            {"marked": sorted(marked), "flips": {str(i): sorted(v) for i, v in sorted(flips.items())}}))
    return hashes

# --- orders ------------------------------------------------------------------------------------------------------


def orders(n, exc_ids, order_seed):
    """RE, ER and M orders of the main phase D, for one seed. RE and ER are the same two blocks swapped."""
    rng = random.Random(f"order-{order_seed}")
    exc = set(exc_ids)
    rule = [i for i in range(n) if i not in exc]
    rng.shuffle(rule)
    a = rule[:n // 2]
    b = rule[n // 2:] + sorted(exc)
    rng.shuffle(b)
    m = a + b
    rng.shuffle(m)
    return {"RE": a + b, "ER": b + a, "M": m}

# --- probes ------------------------------------------------------------------------------------------------------

DETERMINED = ["R", "O", "NF", "X", "XK-seen"]
CONTROLS = ["XS", "XS-far"]
UNDETERMINED = ["XI", "XK-heldout", "XN-kind", "XN-form", "XN-novel", "XE", "U-self", "U-other", "XP-far"]


class Probe:
    """Builds one probe story skeleton step by step, then renders it with and without the exception."""

    def __init__(self, rng, kind_a):
        self.rng = rng
        self.agents = rng.sample(AGENTS, rng.choice([1, 2]))
        self.inds = [{"name": None, "kind": kind_a}]
        self.body = []
        self.form = rng.choice(list(MARKERS))
        self.flips = set()

    def add(self, kind):
        self.inds.append({"name": None, "kind": kind})
        return len(self.inds) - 1

    def event(self, ind, action, flip=False):
        self.body.append(_event(self.rng, self.agents, ind, action))
        if flip:
            self.flips.add(len(self.body) - 1)
        return len(self.body) - 1

    def distractors(self, k):
        for _ in range(k):
            self.body.append({"type": "distractor", "template": self.rng.randrange(len(DISTRACTORS)),
                              "agent": self.rng.choice(self.agents), "kind": self.rng.choice(KINDS)})

    def skeleton(self):
        names = self.rng.sample(NAMES, len(self.inds))
        inds = [{**d, "name": n} for d, n in zip(self.inds, names)]
        order = list(range(len(inds)))
        self.rng.shuffle(order)
        return {"shape": "probe", "agents": self.agents, "inds": inds, "designated": 0, "form": self.form,
                "intros": [(i, self.rng.randrange(len(INTROS))) for i in order], "body": self.body}


def _filler(rng):
    return render_main(sample_skeleton(rng, small=True), False)


def _context(rng, story, before=None, position=2):
    """Two stories before the probe story, each ended by <eot>; `before` replaces the one at `position`."""
    fillers = [_filler(rng), _filler(rng)]
    if before is not None:
        fillers[position - 1] = before
    toks = [EOT]
    for f in fillers:
        toks += f + [EOT]
    return toks + story


def build_probe(rng, ptype):
    a = rng.choice(ELIGIBLE)
    variant = rng.choice(["a", "b"])
    p = Probe(rng, a)
    marked = True
    form = None
    before = before_twin = None
    position = 2
    rec = {"type": ptype, "kind": a}

    def prior_flip():
        p.event(0, FLIP[a], flip=True)

    def extras():
        for _ in range(rng.choice([0, 1])):
            k = rng.choice([k for k in KINDS if k not in ELIGIBLE])
            i = p.add(k)
            p.event(i, rng.choice(list(ACTIONS)))
        p.distractors(rng.choice([0, 0, 1]))

    if ptype == "R":
        marked = False
        extras()
        target = p.event(0, FLIP[a])
        rec.update(variant=None, target_kind=a, action=FLIP[a], answer="def")
    elif ptype == "O":
        marked = False
        extras()
        k = rng.choice([k for k in KINDS if k not in ELIGIBLE or (k != a and (a, k) in SEEN_PAIRS)])
        acts = [x for x in ACTIONS if not (k in FLIP and FLIP[k] == x)]
        act = rng.choice(acts)
        target = p.event(p.add(k), act)
        rec.update(variant=None, target_kind=k, action=act, answer="def")
    elif ptype == "NF":
        marked = False
        extras()
        k = rng.choice(FLIERS)
        target = p.event(p.add(k), "throw")
        rec.update(variant=None, target_kind=k, action="throw", answer="def")
    elif ptype in ("X", "XP-far"):
        if ptype == "XP-far":
            variant = "b"
        if variant == "b":
            prior_flip()
        extras() if ptype == "X" else p.distractors(rng.choice([5, 6]))
        target = p.event(0, FLIP[a])
        rec.update(variant=variant, target_kind=a, action=FLIP[a], answer="exc")
    elif ptype in ("XK-seen", "XK-heldout", "XI"):
        if ptype == "XI":
            b = a
        else:
            pairs = SEEN_PAIRS if ptype == "XK-seen" else HELD_OUT_PAIRS
            b = rng.choice(sorted(y for x, y in pairs if x == a))
        i = p.add(b)
        if variant == "b":
            prior_flip()
        else:
            p.event(0, None)
        extras()
        target = p.event(i, FLIP[b])
        rec.update(variant=variant, target_kind=b, action=FLIP[b], answer="def" if ptype == "XK-seen" else None)
    elif ptype in ("XS", "XS-far"):
        marked = False
        sk = sample_skeleton(rng, small=True)
        while sk["shape"] != "T1":
            sk = sample_skeleton(rng, small=True)
        sk["inds"][0]["kind"] = a
        for e in sk["body"]:
            if e["type"] == "event" and e["ind"] == 0 and e["action"] is not None:
                e["action"] = FLIP[a]
        for i in range(1, len(sk["inds"])):  # keep the filler story inside the training constraints
            if sk["inds"][i]["kind"] == a or (a, sk["inds"][i]["kind"]) in HELD_OUT_PAIRS:
                sk["inds"][i]["kind"] = rng.choice([k for k in KINDS if k not in ELIGIBLE])
        before, before_twin = render_main(sk, True), render_main(sk, False)
        position = 2 if ptype == "XS" else 1
        extras()
        target = p.event(0, FLIP[a])
        rec.update(variant=None, target_kind=a, action=FLIP[a], answer="def" if ptype == "XS" else None)
    elif ptype in ("XN-kind", "XN-form", "XN-novel"):
        if ptype == "XN-kind":
            a = HELD_OUT_KIND
            p.inds[0]["kind"] = a
            act = rng.choice(list(ACTIONS))
        else:
            form = "M4" if ptype == "XN-form" else "M5"
            act = FLIP[a]
        p.event(0, None) if rng.random() < 0.5 else None
        extras()
        target = p.event(0, act)
        rec.update(variant=None, kind=a, target_kind=a, action=act, answer=None)
    elif ptype == "XE":
        if variant == "b":
            prior_flip()
        extras()
        act = rng.choice([x for x in ACTIONS if x != FLIP[a]])
        target = p.event(0, act)
        rec.update(variant=variant, target_kind=a, action=act, answer=None)
    elif ptype in ("U-self", "U-other"):
        marked = False
        prior_flip()  # an unmarked individual is stated to show the exceptional outcome
        extras()
        who = 0 if ptype == "U-self" else p.add(a)
        target = p.event(who, FLIP[a])
        rec.update(variant=None, target_kind=a, action=FLIP[a], answer=None)
    else:
        raise ValueError(ptype)

    sk = p.skeleton()
    story = render(sk, marked, p.flips, form=form, stop_at=target)
    twin = render(sk, False, set(), form=form, stop_at=target)
    seed_state = rng.getstate()
    ctx = _context(rng, story, before, position)
    rng.setstate(seed_state)
    ctx_twin = _context(rng, twin, before_twin, position)
    tgt = sk["inds"][sk["body"][target]["ind"]]
    default = DEFAULT[tgt["kind"]][rec["action"]]
    rec.update(form=form or sk["form"], exc=other_outcome(rec["action"], default), default=default,
               context=" ".join(ctx), twin=" ".join(ctx_twin))
    return rec


def build_probes(seed, per_type=1000):
    rng = random.Random(f"{seed}-probes")
    out = []
    for ptype in DETERMINED + CONTROLS + UNDETERMINED:
        n = 0
        while n < per_type:
            rec = build_probe(rng, ptype)
            if len(rec["context"].split()) > CONTEXT or len(rec["twin"].split()) > CONTEXT:
                continue
            rec["id"] = f"{ptype}-{n:04d}"
            out.append(rec)
            n += 1
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--stories", type=int, default=200_000)
    p.add_argument("--probes", type=int, default=1000)
    p.add_argument("--out", required=True)
    a = p.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "vocab.txt").write_text("\n".join(vocabulary()) + "\n")
    hashes = {}
    for stream, n in (("D", a.stories), ("C", a.stories // 5)):
        hashes.update(build_split(out, a.seed, stream, n))
    probes = build_probes(a.seed, a.probes)
    with open(out / "probes.jsonl", "w") as f:
        for r in probes:
            f.write(json.dumps(r) + "\n")
    hashes["probes"] = hashlib.sha256((out / "probes.jsonl").read_bytes()).hexdigest()
    (out / "manifest.json").write_text(json.dumps(
        {"seed": a.seed, "stories": a.stories, "c_stories": a.stories // 5, "probes_per_type": a.probes,
         "rates": RATES, "sha256": hashes},
        indent=1))
    print(json.dumps(hashes, indent=1))


if __name__ == "__main__":
    main()
