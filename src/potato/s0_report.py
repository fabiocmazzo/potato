"""Exploratory: S0 accuracy of one checkpoint by depth, by history of the queried item and by query.

uv run python -m potato.s0_report CHECKPOINT valid OUT.json          # S0 validation
uv run python -m potato.s0_report CHECKPOINT uncalibrated OUT.json   # S0 without calibrated queries
Runs on the CPU. It only accepts S0 data.
"""
import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from .calibrate import REGIMES
from .data import MISSING, NONE_CLASS, Dataset
from .generate import episode
from .heuristics import assume_failure, assume_success, initial_world
from .models import ARMS
from .persistence import mean
from .world import Kind, Type

SETS = {"valid": "data/valid.npz", "uncalibrated": "data/diagnostic/s0-uncalibrated.npz"}


def build_uncalibrated(path, n=4000):
    """S0 trajectories with queries drawn without calibration, from their own random stream."""
    pad = lambda a: (*a, *(-1,) * (3 - len(a)))
    rows = []
    for i in range(n):
        ep = episode("diagnostic-uncalibrated", 0, i, REGIMES["S0"], calibrated=False)
        q = [(int(k), x, a if a >= 0 else NONE_CLASS, d) for (k, x), a, d in zip(ep.queries, ep.answers, ep.depths)]
        rows.append(([int(t) for t in ep.types], [(int(k), *pad(a)) for k, a in ep.init],
                     [(int(k), *pad(a)) for k, a in ep.actions], [*q, (q[0][0], 0, MISSING, 0)]))
    actions = np.full((n, REGIMES["S0"].lengths[1], 4), -1, np.int8)
    for i, r in enumerate(rows):
        actions[i, :len(r[2])] = r[2]
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, types=np.array([r[0] for r in rows], np.int8), init=np.array([r[1] for r in rows], np.int8),
                        actions=actions, length=np.array([len(r[2]) for r in rows], np.int16),
                        query=np.array([r[3] for r in rows], np.int8))


def history(types, init, actions, x):
    """What happened to x. Only a MOVE can change where an item is.

    stratum: never moved; back at the start; or how it travelled in its last change of place,
    in an agent's hands (direct) or inside something carried (indirect).
    """
    w = initial_world(types, init)
    start, how, failed = w.location(x), None, False
    for k, a in actions:
        here, holder = w.location(x), w.parent[x]
        ok = w.apply(k, a)
        if w.location(x) != here:
            assert k == Kind.MOVE
            how = "direct" if types[holder] == Type.AGENT else "indirect"
        failed |= not ok and k != Kind.MOVE and x in a
    end = w.location(x)
    return {"stratum": "persistence" if how is None else "return" if end == start else how, "start": start, "end": end,
            "failed_attempt": failed, "failures_decide": assume_success(types, init, actions, x) != end,
            "moves_only_right": assume_failure(types, init, actions, x) == end}


@torch.no_grad()
def predict(model, data, index, size=250):
    """Probabilities over the original entity numbers, for the first three queries."""
    gen, out = torch.Generator().manual_seed(0), []
    for i in range(0, len(index), size):
        rows = index[i:i + size]
        batch, target, _ = data.batch(rows, gen)
        prob = torch.softmax(model(batch)[:, :3].float(), -1)
        # Undo the renaming of slots: match each original entity through its answer class.
        slot = data.last_slot
        order = torch.cat([slot, torch.full((len(rows), 1), NONE_CLASS)], 1)
        out.append(prob.gather(2, order[:, None].expand(-1, 3, -1)))
    return torch.cat(out)


class Tracked(Dataset):
    """A dataset that remembers the slot order of its last batch."""
    def batch(self, index, gen):
        before = gen.get_state()
        result = super().batch(index, gen)
        again = torch.Generator().set_state(before)
        self.last_slot = torch.rand(len(index), self.data["types"].shape[1], generator=again).argsort(1)
        assert torch.equal(result[0].types.gather(1, self.last_slot), self.data["types"][index].long())
        return result


def report(model, data):
    n = len(data)
    d = {k: v.numpy() for k, v in data.data.items()}
    q, depth = d["query"], d["query"][:, 0, 3]
    prob = predict(model, data, torch.arange(n))
    target = torch.from_numpy(q[:, :3, 2].astype(np.int64))
    said = prob.argmax(-1)
    right = (said == target).numpy()
    ce = F.nll_loss(prob.clamp_min(1e-12).log().flatten(0, 1), target.flatten(), reduction="none").view(n, 3)
    rows = []
    for i in range(n):
        ev = lambda a: [(Kind(int(r[0])), tuple(int(v) for v in r[1:] if v >= 0)) for r in a]
        rows.append(history(tuple(int(t) for t in d["types"][i]), ev(d["init"][i]),
                            ev(d["actions"][i, :d["length"][i]]), int(q[i, 0, 1])))
        assert rows[-1]["end"] == q[i, 0, 2]
    col = lambda k: np.array([r[k] for r in rows])
    stratum, start = col("stratum"), torch.from_numpy(col("start").astype(np.int64))
    loc, all_rows = right[:, 0], torch.arange(n)
    p_start = prob[all_rows, 0, start]
    still, says_start = stratum == "persistence", (said[:, 0] == start).numpy()
    at_start = (target[:, 0] == start).numpy()
    out = {"cases": n, "location": mean(loc),
           "location_by_depth": {k: mean(loc[depth == k]) for k in (1, 2, 3)},
           "location_by_stratum": {k: mean(loc[stratum == k]) for k in ("persistence", "direct", "indirect", "return")},
           "persistence_by_depth": {k: mean(loc[still & (depth == k)]) for k in (1, 2, 3)},
           "failed_attempt_on_item": {"yes": mean(loc[col("failed_attempt")]), "no": mean(loc[~col("failed_attempt")])},
           "failures_decide_answer": {"yes": mean(loc[col("failures_decide")]), "no": mean(loc[~col("failures_decide")])},
           "persistence_moves_only_rule": {"right": mean(loc[still & col("moves_only_right")]),
                                           "wrong": mean(loc[still & ~col("moves_only_right")])},
           "initial_location": {"is_the_answer": mean(at_start), "is_answered": mean(says_start),
                                "mean_probability_given": mean(p_start),
                                "share_of_errors_when_item_moved": mean(says_start[~loc & ~at_start]),
                                "probability_bins": {f"{a:.1f}-{a + .2:.1f}": {
                                    "given": mean(p_start[m]), "actual": mean(at_start[m])}
                                    for a in (0, .2, .4, .6, .8) if (m := ((p_start >= a) & (p_start < a + .2 + 1e-6 * (a > .7))).numpy()).sum() > 1}}}
    for j, name in ((1, "container"), (2, "holder")):
        none = q[:, j, 2] == NONE_CLASS
        out[name] = {"all": mean(right[:, j]), "excluding_none": mean(right[~none, j]), "only_none": mean(right[none, j]),
                     "says_none_wrongly": mean((said[:, j] == NONE_CLASS).numpy()[~none])}
    out["cross_entropy"] = {k: round(v, 4) for k, v in zip(("location", "container", "holder"), ce.mean(0).tolist())}
    return out


def main(checkpoint, which, out):
    torch.set_num_threads(2)
    if which == "uncalibrated" and not Path(SETS[which]).exists():
        build_uncalibrated(SETS[which])
    saved = torch.load(checkpoint, map_location="cpu", weights_only=False)
    model = ARMS[saved["meta"]["arm"]]()
    model.load_state_dict(saved["model"])
    model.eval()
    data = Tracked(SETS[which])
    result = {"exploratory": True, "arm": saved["meta"]["arm"], "seed": saved["meta"]["seed"], "step": saved["step"],
              "data": which, "sha256": data.sha256, **report(model, data)}
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    Path(out).write_text(json.dumps(result, indent=1) + "\n")


if __name__ == "__main__":
    main(*sys.argv[1:])
