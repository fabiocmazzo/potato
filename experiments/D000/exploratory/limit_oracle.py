"""Exploratory: compare models with an oracle that rejects deep results. See limit-oracle.md.

uv run python experiments/D000/exploratory/limit_oracle.py OUT.json CHECKPOINT...
"""
import json
import sys
from collections import Counter
from pathlib import Path
from random import Random

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).parent))
from validity import answers                                    # noqa: E402

from potato.data import MISSING, NONE_CLASS, Dataset            # noqa: E402
from potato.depth_report import DEPTHS, PATH                    # noqa: E402
from potato.heuristics import initial_world                     # noqa: E402
from potato.models import ARMS                                  # noqa: E402
from potato.persistence import mean                             # noqa: E402
from potato.world import NONE, Kind                             # noqa: E402

LIMIT = 3
QUERIES = ("location", "container", "holder", "shallow")


def moved(kind, args):
    return {Kind.GIVE: 2}.get(kind, 1) if kind not in (Kind.MOVE, Kind.OBSERVE) else None


def effect(w, kind, args):
    """(ends too deep, gets deeper and too deep) for the moved subtree, if a valid action is applied."""
    if (slot := moved(kind, args)) is None:
        return False, False
    x = args[slot]
    tree = [i for i in range(len(w.parent)) if w.parent[i] != NONE and w.inside(i, x)]
    before, after = [w.depth(i) for i in tree], w.copy()
    after.force(kind, args)
    after = [after.depth(i) for i in tree]
    return any(d > LIMIT for d in after), any(d > LIMIT and d > b for d, b in zip(after, before))


def play(types, init, actions, rule=None, refuse=()):
    """Final world under the true rules, with extra rejections. Also the steps rejected and the valid ordinary ones."""
    w, rejected, ordinary = initial_world(types, init), [], []
    for t, (k, a) in enumerate(actions):
        if not all(w.conditions(k, a)):
            continue
        result, create = effect(w, k, a)
        if t in refuse or (rule == "L-result" and result) or (rule == "L-create" and create):
            rejected.append((t, k.name))
            continue
        if not create and moved(k, a) is not None:
            ordinary.append(t)
        w.force(k, a)
    return w, rejected, ordinary


def load(path, index=None):
    z = np.load(path)
    d = {k: z[k] if index is None else z[k][index] for k in z.files}
    ev = lambda a: [(Kind(int(r[0])), tuple(int(v) for v in r[1:] if v >= 0)) for r in a]
    for i in range(len(d["types"])):
        yield tuple(int(t) for t in d["types"][i]), ev(d["init"][i]), ev(d["actions"][i, :d["length"][i]]), d["query"][i]


def check_training(n=20_000):
    """On V1 training data the alternative rules must never differ from the true ones."""
    index, seen = np.sort(np.random.default_rng(5).choice(2_000_000, n, replace=False)), Counter()
    for types, init, actions, _ in load("data/train.npz", index):
        for rule in ("L-create", "L-result"):
            seen[rule] += len(play(types, init, actions, rule)[1])
    return {"trajectories": n, "valid_actions_rejected": {r: seen[r] for r in ("L-create", "L-result")}}


def oracles(d):
    out = {k: [] for k in ("truth", "L-create", "L-result", "placebo")}
    state, kinds = {k: [] for k in ("L-create", "L-result", "placebo")}, {"L-create": Counter(), "L-result": Counter()}
    for i, (types, init, actions, query) in enumerate(load(PATH.format(d))):
        ask = lambda w: [NONE_CLASS if (a := w.answer(Kind(int(q[0])), int(q[1]))) == NONE else a for q in query]
        true, _, ordinary = play(types, init, actions)
        out["truth"].append(ask(true))
        for rule in ("L-create", "L-result"):
            w, rejected, _ = play(types, init, actions, rule)
            kinds[rule].update(k for _, k in rejected)
            out[rule].append(ask(w)), state[rule].append(w.parent != true.parent)
            if rule == "L-create":
                n = len(rejected)
        pick = Random(f"placebo/{d}/{i}").sample(ordinary, min(n, len(ordinary)))
        w = play(types, init, actions, refuse=set(pick))[0]
        out["placebo"].append(ask(w)), state["placebo"].append(w.parent != true.parent)
    return {k: np.array(v) for k, v in out.items()}, {k: np.array(v) for k, v in state.items()}, kinds


def compare(said, o, asked, q):
    """Model answers against the oracles for query q."""
    s, t = said[asked, q], o["truth"][asked, q]
    wrong = s != t
    rate, out = lambda v: mean(v) if len(v) > 1 else None, {"accuracy": mean(~wrong)}
    for name in ("L-create", "L-result", "placebo"):
        a = o[name][asked, q]
        differ = a != t
        out[name] = {"accuracy_where_equal": rate(~wrong[~differ]), "accuracy_where_different": rate(~wrong[differ]),
                     "says_alternative_where_different": rate((s == a)[differ]),
                     "errors_matching_all": rate((s == a)[wrong]), "errors_matching_where_different": rate((s == a)[wrong & differ]),
                     "share_of_errors_where_different": rate(differ[wrong])}
    # Head to head: cases in which the limit and the placebo name different wrong answers.
    a, b = o["L-create"][asked, q], o["placebo"][asked, q]
    both = wrong & (a != t) & (b != t) & (a != b)
    out["errors_where_limit_and_placebo_compete"] = {"n": int(both.sum()), "match_limit": rate((s == a)[both]), "match_placebo": rate((s == b)[both])}
    return out


def main(out, *checkpoints):
    torch.set_num_threads(2)
    result = {"exploratory": True, "limit": LIMIT, "training_check": check_training(), "oracles": {}, "models": {}}
    data, o, state = {}, {}, {}
    for d in DEPTHS:
        data[d] = Dataset(PATH.format(d))
        o[d], state[d], kinds = oracles(d)
        assert np.array_equal(o[d]["truth"][:, :3], data[d].data["query"][:, :3, 2].numpy())
        result["oracles"][d] = {r: {"answer_differs": {n: mean((o[d][r] != o[d]["truth"])[data[d].data["query"][:, q, 2].numpy() != MISSING, q])
                                                       for q, n in enumerate(QUERIES)}, "state_differs": mean(state[d][r])} for r in state[d]}
        result["oracles"][d]["rejected_actions"] = {r: dict(c) for r, c in kinds.items()}
    pooled = {k: np.concatenate([o[d][k] for d in DEPTHS]) for k in o[4]}
    asked = {d: data[d].data["query"][..., 2].numpy() != MISSING for d in DEPTHS}
    every = np.concatenate([asked[d] for d in DEPTHS])
    result["oracles"]["all"] = {r: {n: mean((pooled[r] != pooled["truth"])[every[:, q], q]) for q, n in enumerate(QUERIES)} for r in state[4]}
    for c in checkpoints:
        saved = torch.load(c, map_location="cpu", weights_only=False)
        model = ARMS[saved["meta"]["arm"]]().eval()
        model.load_state_dict(saved["model"])
        said = {d: answers(model, data[d]) for d in DEPTHS}
        both = np.concatenate([said[d] for d in DEPTHS])
        result["models"][saved["meta"]["arm"]] = {
            "seed": saved["meta"]["seed"], "step": saved["step"],
            **{n: compare(both, pooled, every[:, q], q) for q, n in enumerate(QUERIES)},
            "location_by_depth": {d: compare(said[d], o[d], asked[d][:, 0], 0) for d in DEPTHS}}
    Path(out).write_text(json.dumps(result, indent=1) + "\n")


if __name__ == "__main__":
    main(*sys.argv[1:])
