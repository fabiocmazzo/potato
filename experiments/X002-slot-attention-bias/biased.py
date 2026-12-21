"""POTATO-B-LM-bias (X002) and POTATO-B-LM-bias-only (X002-B).

X002: X001's model, with the slots also biasing the attention of the upper blocks. Bias for token i looking
at token j (j in an earlier chunk only):
    lambda_h * log(N * sum_k read_i(k) * write_j(k))
where write_j is how much each slot read j when j's chunk was written (normalized over the slots) and read_i is
i's attention over the slots as they were after the previous chunk. See plan.md.

X002-B (content=False, center=True, balanced lambda): the residual read of the slots (CrossRead) is removed,
so the bias is the memory's only way into the Transformer; the share is centred per query over the earlier
chunks; lambda starts at +0.1, -0.1, +0.1, -0.1 in every block. See ../X002B-bias-only/plan.md.

With the defaults the model, its parameters and its outputs are X002's.
"""
import sys
from pathlib import Path

import torch
from torch import nn

sys.path.insert(0, str(Path(__file__).parents[1] / "X001-tinystories"))
from model import ID_DIM, PotatoBLM, rotate  # noqa: E402

EPS = 1e-4


class Affinity(nn.Module):
    """Read affinity of every token over the slots it may see, and the per-head scale of the bias."""
    def __init__(self, d, ds, heads):
        super().__init__()
        self.norm = nn.LayerNorm(d)
        self.q, self.k = nn.Linear(d, ds, bias=False), nn.Linear(ds + ID_DIM, ds, bias=False)
        self.scale = nn.Parameter(torch.zeros(heads))

    def forward(self, x, seen):
        """x: (B, C, L, d); seen: (B, C, N, ds + ID_DIM) -> (B, T, N)"""
        q, k = self.q(self.norm(x)), self.k(seen)
        return torch.softmax(q @ k.transpose(-1, -2) / q.shape[-1] ** 0.5, -1).flatten(1, 2)


def attention(block, x, pos, mask):
    """The attention probabilities of a Block (models.Block), for analysis. (B, H, T, T)"""
    q, k, _ = (y.unflatten(-1, (block.heads, -1)).transpose(1, 2) for y in block.qkv(block.n1(x)).chunk(3, -1))
    q, k = rotate(q, pos).float(), rotate(k, pos).float()
    logits = q @ k.transpose(-1, -2) / q.shape[-1] ** 0.5
    if mask.dtype == torch.bool:
        logits = logits.masked_fill(~mask, float("-inf"))
    else:
        logits = logits + mask.float()
    return logits.softmax(-1)


class PotatoBLMBias(PotatoBLM):
    def __init__(self, content=True, center=False, scale_init=None, **kw):
        super().__init__(**kw)
        self.content, self.center = content, center
        if not content:
            del self.reads                    # created by the parent (keeps the other initial weights), then removed
        d, ds, heads = self.embed.weight.shape[1], self.memory.ds, self.upper[0].heads
        self.affinity = nn.ModuleList(Affinity(d, ds, heads) for _ in self.upper)
        if scale_init is not None:
            for a in self.affinity:
                a.scale.data.copy_(torch.tensor(scale_init, dtype=a.scale.dtype))
        chunk_of = torch.arange(self.context) // self.chunk
        self.register_buffer("earlier", chunk_of[None, :] < chunk_of[:, None], persistent=False)
        # X002: nobias = content only, nocontent = bias only. X002-B has no content path.
        self.modes = ("on", "off", "other", "nobias", "nocontent") if content else ("on", "off", "other")

    def share(self, read, write, t):
        """log(N * sum_k read_i(k) write_j(k)) for j in an earlier chunk than i, else 0. (B, T, T)

        With center, the mean over each query's earlier chunks is subtracted."""
        share = torch.log(write.shape[-1] * (read.float() @ write.float().transpose(1, 2)) + EPS)
        earlier = self.earlier[:t, :t]
        share = torch.where(earlier, share, torch.zeros((), device=share.device))
        if self.center:
            count = earlier.sum(-1).clamp_min(1)
            share = torch.where(earlier, share - (share.sum(-1) / count)[..., None], torch.zeros((), device=share.device))
        return share

    def bias(self, read, write, scale, t):
        """read, write: (B, T, N) -> additive attention mask (B, H, T, T).

        The causal mask is applied after the multiplication by lambda, so it holds whatever lambda's sign."""
        share = self.share(read, write, t)
        mask = scale.float()[None, :, None, None] * share[:, None]
        mask = mask.masked_fill(~self.causal[:t, :t], float("-inf"))
        return mask.to(torch.get_autocast_dtype("cuda") if torch.is_autocast_enabled() else read.dtype)

    def forward(self, idx, slots="on", ent=None, generator=None, keep_attention=False, edit=None):
        """slots: on; off (no bias, no content); other (another story's memory); nobias; nocontent."""
        b, t = idx.shape
        pos = torch.arange(t, device=idx.device).expand(b, -1).float()
        mask = self.causal[:t, :t]
        x = self.embed(idx)
        for block in self.lower:
            x = block(x, pos, mask)
        if ent is None:
            ent = self.memory.identities(b, idx.device, generator)
        seen, after, writes = self.memory(x, ent, self.chunk, True, edit)
        w = writes.float().mean(2).permute(0, 1, 3, 2).flatten(1, 2)                      # B, T, N
        write = w / w.sum(-1, keepdim=True).clamp_min(1e-9)
        if slots == "other":
            seen, write = seen.roll(1, 0), write.roll(1, 0)
        use_bias = slots in ("on", "other", "nocontent")
        use_content = self.content and slots in ("on", "other", "nobias")
        reads, shares, mass = [], [], []
        for l, (block, aff) in enumerate(zip(self.upper, self.affinity)):
            m = mask
            if use_bias:
                r = aff(x.unflatten(1, (t // self.chunk, self.chunk)), seen)
                m = self.bias(r, write, aff.scale, t)
                if keep_attention:
                    shares.append(self.share(r, write, t))
            if keep_attention:
                # Attention mass on earlier chunks, per head, with this mask and with the causal mask only.
                rows = self.earlier[:t, :t].any(-1)
                on_earlier = lambda p: (p * self.earlier[:t, :t]).sum(-1)[..., rows].mean((0, 2))
                mass.append({"with": on_earlier(attention(block, x, pos, m)).tolist(),
                             "without": on_earlier(attention(block, x, pos, mask)).tolist()})
            x = block(x, pos, m)
            if use_content:
                y, att = self.reads[l](x.unflatten(1, (t // self.chunk, self.chunk)), seen, keep_attention)
                x = y.flatten(1, 2)
                reads.append(att)
        logits = self.head(self.norm(x))
        if keep_attention:
            return logits, {"writes": writes, "reads": reads, "after": after, "ent": ent,
                            "write_affinity": write, "write_intensity": w.sum(-1), "shares": shares,
                            "earlier_mass": mass}
        return logits

    def gates(self):
        return [torch.tanh(r.gate).item() for r in self.reads] if self.content else []

    def scales(self):
        return [a.scale.tolist() for a in self.affinity]
