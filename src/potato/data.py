"""Episodes as arrays. Models receive a Batch, which carries no diagnostics.

Build a set: uv run python -m potato.data train S0 20000 data/train-20k.npz
"""
import hashlib
import json
import os
import shutil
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


def _save_npz(path, arrays):
    tmp = Path(path).with_name(Path(path).name + ".tmp")
    with open(tmp, "wb") as f:
        np.savez_compressed(f, **arrays)
    os.replace(tmp, path)


def _build_chunk(pool, split, seed, regime, start, end, longest):
    m = end - start
    actions = np.full((m, longest, 4), -1, np.int8)
    types, init = np.zeros((m, N_ENTITIES), np.int8), np.zeros((m, N_INIT, 4), np.int8)
    length, query = np.zeros(m, np.int16), np.zeros((m, N_QUERIES, 4), np.int8)
    for i, (t, f, a, q) in enumerate(pool.imap(partial(_row, split, seed, regime), range(start, end), chunksize=64)):
        types[i], init[i], query[i], length[i] = t, f, q, len(a)
        actions[i, :len(a)] = a
    return {"types": types, "init": init, "actions": actions, "length": length, "query": query}


def build(split, regime, n, path, seed=0, chunk_size=50_000):
    """Build an .npz dataset, saving resumable chunks when n > chunk_size."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    longest = REGIMES[regime].lengths[1]
    if n <= chunk_size:
        with Pool() as pool:
            _save_npz(path, _build_chunk(pool, split, seed, regime, 0, n, longest))
        return
    parts = path.with_name(path.name + ".parts")
    meta = {"split": split, "regime": regime, "n": n, "seed": seed, "chunk_size": chunk_size}
    meta_file = parts / "meta.json"
    if not meta_file.exists() or json.loads(meta_file.read_text()) != meta:
        shutil.rmtree(parts, ignore_errors=True)
        parts.mkdir(parents=True, exist_ok=True)
        meta_file.write_text(json.dumps(meta) + "\n")
    ranges = [(s, min(s + chunk_size, n)) for s in range(0, n, chunk_size)]
    missing = [(s, e, parts / f"{s:08d}_{e:08d}.npz") for s, e in ranges if not (parts / f"{s:08d}_{e:08d}.npz").exists()]
    if missing:
        with Pool() as pool:
            for s, e, part in missing:
                _save_npz(part, _build_chunk(pool, split, seed, regime, s, e, longest))
                print(f"{split}/{regime}: {e}/{n} ({100 * e // n}%)", flush=True)
    loaded = [np.load(parts / f"{s:08d}_{e:08d}.npz") for s, e in ranges]
    arrays = {k: np.concatenate([d[k] for d in loaded], axis=0) for k in loaded[0].files}
    for d in loaded:
        d.close()
    _save_npz(path, arrays)
    shutil.rmtree(parts)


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
