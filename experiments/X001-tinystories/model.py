"""POTATO-B-LM: a causal Transformer with POTATO-B's bound slot memory in the middle.

Lower blocks read the tokens as usual. The slot memory then runs once per chunk of CHUNK tokens,
with the update of POTATO-B (src/potato/models.py: ReadLoop with exchange, gated slot update),
except that each slot reads its own view of the chunk by attention instead of being given a role.
Upper blocks read the slots as they were at the end of the previous chunk, through a gate that
starts closed, so the model can ignore the memory.

Slot identities are random unit vectors drawn again for every sequence, as entity identifiers are
in D000: a slot is an address, not a learned type.
"""
import torch
import torch.nn.functional as F
from torch import nn

from potato.models import Block, Gru, ReadLoop, rotate  # noqa: F401  (rotate used by Block)

ID_DIM = 64
SCALE = ID_DIM ** 0.5


class CrossRead(nn.Module):
    """Tokens of chunk c read the slots after chunk c - 1, behind a tanh gate that starts at 0."""
    def __init__(self, d, ds, heads):
        super().__init__()
        self.heads = heads
        self.norm = nn.LayerNorm(d)
        self.q = nn.Linear(d, d, bias=False)
        self.k, self.v = nn.Linear(ds + ID_DIM, d, bias=False), nn.Linear(ds + ID_DIM, d, bias=False)
        self.o = nn.Linear(d, d, bias=False)
        self.gate = nn.Parameter(torch.zeros(1))

    def forward(self, x, memory, keep_attention=False):
        """x: (B, C, L, d) tokens by chunk; memory: (B, C, N, ds + ID_DIM) slots seen by each chunk."""
        split = lambda y: y.unflatten(-1, (self.heads, -1)).transpose(2, 3)      # B, C, H, *, c
        q, k, v = split(self.q(self.norm(x))), split(self.k(memory)), split(self.v(memory))
        att = torch.softmax(q @ k.transpose(-1, -2) / q.shape[-1] ** 0.5, -1)       # B, C, H, L, N
        y = self.o((att @ v).transpose(2, 3).flatten(3))
        return x + torch.tanh(self.gate) * y, (att if keep_attention else None)


class SlotMemory(nn.Module):
    """POTATO-B's update, one step per chunk."""
    def __init__(self, d, ds=160, slots=16, heads=4, rounds=8):
        super().__init__()
        self.slots, self.ds, self.heads = slots, ds, heads
        self.down = nn.Linear(d, ds)
        self.norm_in = nn.LayerNorm(ds)
        # Each slot reads the chunk: this replaces the role that D000 gives with every event.
        self.wq, self.wk, self.wv = (nn.Linear(ds + ID_DIM, ds, bias=False), nn.Linear(ds, ds, bias=False),
                                     nn.Linear(ds, ds, bias=False))
        self.event = nn.Linear(ds, ds)
        self.init = nn.Linear(ID_DIM, ds)
        self.start1, self.start2 = nn.Linear(3 * ds + ID_DIM, ds), nn.Linear(ds, ds)
        self.update = ReadLoop(ds, heads, rounds, exchange=True)
        self.gate, self.cand = nn.Linear(3 * ds + ID_DIM, ds), nn.Linear(3 * ds + ID_DIM, ds)
        self.norm = nn.LayerNorm(ds, elementwise_affine=False)

    def identities(self, b, device, generator=None):
        ids = torch.randn(b, self.slots, ID_DIM, device=device, generator=generator)
        return F.normalize(ids, dim=-1) * SCALE

    def start(self, ent):
        return self.norm(self.init(ent))

    def write(self, h, ent, tokens):
        """One chunk. h: (B, N, ds); tokens: (B, L, ds). Returns the new slots and the write attention."""
        memory = torch.cat([h, ent], -1)
        q = self.wq(memory).unflatten(-1, (self.heads, -1)).transpose(1, 2)       # B, H, N, c
        k = self.wk(tokens).unflatten(-1, (self.heads, -1)).transpose(1, 2)       # B, H, L, c
        v = self.wv(tokens).unflatten(-1, (self.heads, -1)).transpose(1, 2)
        att = torch.softmax(q @ k.transpose(-1, -2) / q.shape[-1] ** 0.5, -1)    # B, H, N, L
        role = (att @ v).transpose(1, 2).flatten(2)                               # B, N, ds
        e = self.event(tokens.mean(1))[:, None].expand(-1, h.shape[1], -1)
        start = torch.cat([e, role, memory], -1)
        z = self.update(torch.tanh(self.start2(F.gelu(self.start1(start)))), memory)
        x = torch.cat([memory, role, z], -1)
        return self.norm(h + torch.sigmoid(self.gate(x)) * torch.tanh(self.cand(x))), att

    def forward(self, x, ent, chunk, keep_attention=False, edit=None):
        """x: (B, T, d) -> slots seen by each chunk (B, C, N, ds + ID_DIM), states after each chunk.

        edit(c, h) may replace the slots after chunk c (interventions at test time)."""
        b, t, _ = x.shape
        tokens = self.norm_in(self.down(x)).unflatten(1, (t // chunk, chunk))    # B, C, L, ds
        h = self.start(ent).to(tokens.dtype)
        seen, after, writes = [], [], []
        for c in range(t // chunk):
            seen.append(torch.cat([h, ent.to(h.dtype)], -1))
            h, att = self.write(h, ent.to(h.dtype), tokens[:, c])
            h = h.to(tokens.dtype)
            if edit is not None:
                h = edit(c, h)
            after.append(h)
            if keep_attention:
                writes.append(att)
        return (torch.stack(seen, 1), torch.stack(after, 1),
                torch.stack(writes, 1) if keep_attention else None)


class PotatoBLM(nn.Module):
    def __init__(self, vocab=4096, d=256, heads=4, lower=3, upper=3, chunk=32, slots=16, ds=160, rounds=8,
                 context=512):
        super().__init__()
        self.chunk, self.context = chunk, context
        self.embed = nn.Embedding(vocab, d)
        self.lower = nn.ModuleList(Block(d, heads) for _ in range(lower))
        self.memory = SlotMemory(d, ds, slots, heads, rounds)
        self.upper = nn.ModuleList(Block(d, heads) for _ in range(upper))
        self.reads = nn.ModuleList(CrossRead(d, ds, heads) for _ in range(upper))
        self.norm = nn.LayerNorm(d)
        self.head = nn.Linear(d, vocab, bias=False)
        self.head.weight = self.embed.weight
        nn.init.normal_(self.embed.weight, std=0.02)        # tied output: N(0, 1) would start at a loss near 37
        causal = torch.ones(context, context, dtype=torch.bool).tril()
        self.register_buffer("causal", causal, persistent=False)

    def forward(self, idx, slots="on", ent=None, generator=None, keep_attention=False, edit=None):
        """idx: (B, T) with T a multiple of the chunk.

        slots: "on"; "off" (the reads add nothing); "other" (each row reads the slots of the next row)."""
        b, t = idx.shape
        pos = torch.arange(t, device=idx.device).expand(b, -1).float()
        mask = self.causal[:t, :t]
        x = self.embed(idx)
        for block in self.lower:
            x = block(x, pos, mask)
        if ent is None:
            ent = self.memory.identities(b, idx.device, generator)
        seen, after, writes = self.memory(x, ent, self.chunk, keep_attention, edit)
        if slots == "other":
            seen = seen.roll(1, 0)
        reads = []
        for block, read in zip(self.upper, self.reads):
            x = block(x, pos, mask)
            if slots != "off":
                y, att = read(x.unflatten(1, (t // self.chunk, self.chunk)), seen, keep_attention)
                x = y.flatten(1, 2)
                reads.append(att)
        logits = self.head(self.norm(x))
        if keep_attention:
            return logits, {"writes": writes, "reads": reads, "after": after, "ent": ent}
        return logits

    def gates(self):
        return [torch.tanh(r.gate).item() for r in self.reads]
