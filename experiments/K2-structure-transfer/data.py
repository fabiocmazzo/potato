"""Batches of the K2 arms. Phase 2 is the same for every arm with the same seed; BIND and BROKEN draw the same
windows in phase 1; TEXT draws from stories that phase 2 never reads."""
from pathlib import Path

import numpy as np
import torch

ARMS = ("BIND", "BROKEN", "TEXT", "NONE")
PHASE2_SHARE = 0.75                                        # the rest of the training stories is for TEXT


class Windows:
    """Windows of context + 1 tokens that start at the beginning of a story."""
    def __init__(self, tokens, starts, context, first=0, last=None):
        self.tokens = np.memmap(tokens, dtype=np.uint16, mode="r")
        last = len(self.tokens) if last is None else last
        self.starts = starts[(starts >= first) & (starts + context + 1 <= last)]
        self.context = context

    def batch(self, rng, b):
        s = rng.choice(self.starts, b)
        return torch.from_numpy(np.stack([self.tokens[i:i + self.context + 1] for i in s]).astype(np.int64))


def border(starts):
    return int(starts[int(PHASE2_SHARE * len(starts))])


def phase1(arm, text, sym, context=512):
    text, sym = Path(text), Path(sym)
    if arm == "TEXT":
        starts = np.load(text / "train.starts.npy")
        return Windows(text / "train.bin", starts, context, first=border(starts))
    return Windows(sym / f"train-{arm.lower()}.bin", np.load(sym / "train.starts.npy"), context)


def phase2(text, context=512):
    starts = np.load(Path(text) / "train.starts.npy")
    return Windows(Path(text) / "train.bin", starts, context, last=border(starts))


def batches(windows, seed, phase, steps, b):
    """The arm is not part of the seed, on purpose."""
    rng = np.random.default_rng([seed, phase])
    for _ in range(steps):
        yield windows.batch(rng, b)
