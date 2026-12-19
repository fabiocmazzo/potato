"""Interpolated Kneser–Ney n-gram model on token ids (audit G10): what local word statistics alone predict."""
import numpy as np

BITS = 11  # token ids < 2048


def _keys(ids, k):
    n = len(ids) - k + 1
    key = np.zeros(n, dtype=np.int64)
    for i in range(k):
        key = (key << BITS) | ids[i:i + n].astype(np.int64)
    return key


def _group(sorted_keys, values):
    """Sum values and count entries per context (key >> BITS); keys must be sorted."""
    ctx = sorted_keys >> BITS
    starts = np.flatnonzero(np.r_[True, ctx[1:] != ctx[:-1]])
    return ctx[starts], np.add.reduceat(values, starts), np.diff(np.r_[starts, len(ctx)])


class KneserNey:
    def __init__(self, ids, vocab_size, order=5, discount=0.75):
        assert vocab_size < (1 << BITS)
        self.order, self.d, self.v = order, discount, vocab_size
        ids = np.asarray(ids, dtype=np.int64)
        self.tables = {}
        for k in range(1, order + 1):
            if k == order:
                keys, counts = np.unique(_keys(ids, k), return_counts=True)
            else:  # continuation counts: distinct left extensions of each k-gram
                longer = np.unique(_keys(ids, k + 1))
                keys, counts = np.unique(longer & ((1 << (BITS * k)) - 1), return_counts=True)
            ctx, total, types = _group(keys, counts)
            self.tables[k] = (keys, counts, ctx, total, types)

    @staticmethod
    def _find(arr, key):
        i = np.searchsorted(arr, key)
        return i if i < len(arr) and arr[i] == key else -1

    def prob(self, history, w):
        """P(w | history), history a sequence of token ids (only the last order-1 are used)."""
        keys, counts, *_ = self.tables[1]
        i = self._find(keys, w)
        c1 = counts[i] if i >= 0 else 0
        total1 = counts.sum()
        p = (max(c1 - self.d, 0) + self.d * len(keys) / self.v) / total1
        hist = list(history)[-(self.order - 1):]
        for k in range(2, self.order + 1):
            if len(hist) < k - 1:
                break
            h = hist[len(hist) - (k - 1):]
            hkey = 0
            for t in h:
                hkey = (hkey << BITS) | int(t)
            keys, counts, ctx, total, types = self.tables[k]
            j = self._find(ctx, hkey)
            if j < 0:
                continue
            i = self._find(keys, (hkey << BITS) | int(w))
            c = counts[i] if i >= 0 else 0
            p = max(c - self.d, 0) / total[j] + self.d * types[j] / total[j] * p
        return float(p)
