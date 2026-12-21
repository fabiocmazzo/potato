"""Where does BIND still fail at the end of stage A? Inference on the held-out symbolic stories. Descriptive, post hoc.

uv run --group x001 python experiments/K2-structure-transfer/stage_a_errors.py
"""
import collections
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).parent))
import symbolic_checker as ck  # noqa: E402
from model import LM, SYMBOL  # noqa: E402

STATE = ("HAS", "PUT", "GIVE", "GET", "TAKE", "MOVETO", "MOVEFROM")
dev = torch.device("cuda")
ids = np.fromfile("data/K2/sym/valid-bind.bin", dtype=np.uint16).astype(np.int64)
starts = np.load("data/K2/sym/valid.starts.npy").tolist() + [len(ids)]
stories = [ids[a:b].tolist() for a, b in zip(starts, starts[1:])]
for steps in (1000, 3000):
    m = LM().to(dev).eval()
    m.load_state_dict(torch.load(f"runs/K2/stageA-BIND-s100-p{steps}/end-of-phase1.pt", map_location=dev)["model"])
    t, what = collections.defaultdict(lambda: [0, 0]), collections.Counter()

    def add(k, ok):
        t[k][0] += ok
        t[k][1] += 1
    for s in range(0, len(stories), 128):
        part = stories[s:s + 128]
        x = torch.zeros(len(part), max(map(len, part)), dtype=torch.long)
        for r, y in enumerate(part):
            x[r, :len(y)] = torch.tensor(y)
        with torch.no_grad(), torch.autocast("cuda", torch.bfloat16):
            best = m(x.to(dev), SYMBOL).argmax(-1).cpu() + SYMBOL[0]
        for r, y in enumerate(part):
            p = ck.parse(y)
            for q, (v, i, a) in enumerate(p):
                if v not in ("WHO", "WHERE", "WHAT"):
                    continue
                got, true = int(best[r, i + 1]), a[1]
                ok = got == true
                o = true if v == "WHAT" else a[0]
                ev = [(k, u, b) for k, (u, _, b) in enumerate(p[:q]) if u in STATE and o in b]
                since = [(u, b) for u, _, b in p[ev[-1][0] + 1:q] if o in b or (v == "WHAT" and a[0] in b)]
                add(f"{v} all", ok)
                add(f"{v} changes {min(len(ev) - 1, 4)}", ok)
                add(f"{v} last event {ev[-1][1]}", ok)
                add(f"{v} sentences since {min((q - ev[-1][0] - 1) // 3 * 3, 9)}+", ok)
                add(f"{v} mentions since {min(len(since), 3)}", ok)
                if v == "WHAT":
                    had = {b[-1] if u in ("GIVE", "GET") else b[1] for u, _, b in p[:q] if u in STATE and a[0] in b}
                    add(f"WHAT objects the person touched {min(len(had), 4)}", ok)
                if not ok:
                    past = [c for _, _, b in p[:q] for c in b]
                    typ = {"WHO": "N", "WHERE": "P", "WHAT": "O"}[v]
                    misled = any(got in b for u, b in since if u in ("LOOK", "SEEK"))
                    earlier = v != "WHAT" and any(got in b for _, u, b in ev)
                    what[v, "not in the story" if got not in past else "wrong type" if ck.kind(got) != typ
                         else "misleading mention" if misled else "earlier holder/place or origin" if earlier else "other"] += 1
    print(f"\n== BIND, {steps} steps")
    for k in sorted(t):
        print(f"{k:42} {100 * t[k][0] / t[k][1]:5.1f}%  n={t[k][1]}")
    print(dict(what))
