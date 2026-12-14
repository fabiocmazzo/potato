"""Episodes as arrays. Models receive a Batch, which carries no diagnostics.

Build a set: uv run python -m potato.data train S0 20000 data/train-20k.npz
"""
import hashlib
import sys
from dataclasses import dataclass
from functools import partial
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import torch

from .calibrate import REGIMES
from .generate import N_ENTITIES, episode

ID_DIM = 64
N_INIT = 10
N_QUERIES = 4                     # the fourth is the shallow control and may be missing
MISSING = -2                      # no such query; ignored by the loss
NONE_CLASS = N_ENTITIES           # answer class for "none"


@dataclass
class Batch:
    ids: torch.Tensor             # B, N, ID_DIM   random identifiers
    types: torch.Tensor           # B, N
    kind: torch.Tensor            # B, L           initial facts, then actions
    args: torch.Tensor            # B, L, 3        entity slots, -1 if unused
    length: torch.Tensor          # B              real number of events
    q_kind: torch.Tensor          # B, Q
    q_arg: torch.Tensor           # B, Q


def _row(split, seed, regime, i):
    ep = episode(split, seed, i, REGIMES[regime])
    pad = lambda a: (*a, *(-1,) * (3 - len(a)))
    q = [(int(k), x, a if a >= 0 else NONE_CLASS, d) for (k, x), a, d in zip(ep.queries, ep.answers, ep.depths)]
    q += [(int(q[0][0]), 0, MISSING, 0)] * (N_QUERIES - len(q))
    return ([int(t) for t in ep.types], [(int(k), *pad(a)) for k, a in ep.init],
            [(int(k), *pad(a)) for k, a in ep.actions], q)


def build(split, regime, n, path, seed=0):
    longest = REGIMES[regime].lengths[1]
    actions = np.full((n, longest, 4), -1, np.int8)
    types, init = np.zeros((n, N_ENTITIES), np.int8), np.zeros((n, N_INIT, 4), np.int8)
    length, query = np.zeros(n, np.int16), np.zeros((n, N_QUERIES, 4), np.int8)
    with Pool() as pool:
        for i, (t, f, a, q) in enumerate(pool.imap(partial(_row, split, seed, regime), range(n), chunksize=64)):
            types[i], init[i], query[i], length[i] = t, f, q, len(a)
            actions[i, :len(a)] = a
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, types=types, init=init, actions=actions, length=length, query=query)


class Dataset:
    def __init__(self, path, device="cpu"):
        raw = np.load(path)
        self.sha256 = hashlib.sha256(Path(path).read_bytes()).hexdigest()
        self.data = {k: torch.from_numpy(raw[k]).to(device) for k in raw.files}
        self.device = device

    def __len__(self):
        return len(self.data["types"])

    def batch(self, index, gen):
        """Fresh identifiers, slot order and fact order for the given rows.

        Returns the batch, the targets and the depths. `gen` must live on the dataset's device.
        """
        d = {k: v[index].long() for k, v in self.data.items()}
        b, dev = len(index), self.device
        slot = torch.rand(b, N_ENTITIES, device=dev, generator=gen).argsort(1)      # old slot -> new slot
        order = torch.rand(b, N_INIT, device=dev, generator=gen).argsort(1)
        types = torch.empty_like(d["types"]).scatter_(1, slot, d["types"])
        table = torch.cat([slot, torch.full((b, 1), NONE_CLASS, device=dev),        # none stays none
                           torch.full((b, 1), MISSING, device=dev),
                           torch.full((b, 1), -1, device=dev)], 1)                  # index -1 stays -1
        rename = lambda x: table.gather(1, (x % (N_ENTITIES + 3)).flatten(1)).view_as(x)
        init = d["init"].gather(1, order[..., None].expand(-1, -1, 4))
        longest = int(d["length"].max())
        events = torch.cat([init, d["actions"][:, :longest]], 1)
        ids = torch.randn(b, N_ENTITIES, ID_DIM, device=dev, generator=gen)
        ids = ids / ids.norm(dim=-1, keepdim=True)
        q = d["query"]
        return (Batch(ids, types, events[..., 0].clamp(min=0), rename(events[..., 1:]), d["length"] + N_INIT,
                      q[..., 0], rename(q[..., 1])), rename(q[..., 2]), q[..., 3])


if __name__ == "__main__":
    build(sys.argv[1], sys.argv[2], int(sys.argv[3]), sys.argv[4])
