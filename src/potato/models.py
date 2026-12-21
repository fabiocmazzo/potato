"""The arms of D000. Equations and names follow docs/architecture.md.

Every model maps a Batch to logits of shape (batch, queries, N + 1): one score per entity
slot of the episode, plus "none". None of them contains a rule of the world.
"""
import torch
import torch.nn.functional as F
from torch import nn

from .data import ID_DIM
from .world import Kind, Type

ROLES = 3
SCALE = ID_DIM ** 0.5                 # unit-length identifiers, rescaled to unit variance


class Gru(nn.Module):
    """A GRU cell, written out so that it compiles."""
    def __init__(self, x, h):
        super().__init__()
        self.x, self.h = nn.Linear(x, 3 * h), nn.Linear(h, 3 * h)

    def forward(self, x, h):
        rx, ux, nx = self.x(x).chunk(3, -1)
        rh, uh, nh = self.h(h).chunk(3, -1)
        new = torch.tanh(nx + torch.sigmoid(rx + rh) * nh)
        update = torch.sigmoid(ux + uh)
        return update * h + (1 - update) * new


class Interface(nn.Module):
    """Event encoder and answer head, the same in every arm."""
    def __init__(self, d):
        super().__init__()
        self.kind = nn.Embedding(len(Kind), d)
        self.type_embedding = nn.Embedding(len(Type), ID_DIM)
        self.role = nn.ModuleList(nn.Linear(ID_DIM, d, bias=False) for _ in range(ROLES))
        self.mix = nn.Linear(d, d)
        self.out, self.point = nn.Linear(d, d), nn.Linear(d, ID_DIM)
        self.none = nn.Parameter(torch.randn(ID_DIM))

    def entities(self, batch):
        return batch.ids * SCALE + self.type_embedding(batch.types)

    def encode(self, kind, args, ent):
        """kind: (B, L); args: (B, L, up to 3) -> (B, L, d)"""
        e = self.kind(kind)
        for k in range(args.shape[-1]):
            a = args[..., k]
            u = ent.gather(1, a.clamp(min=0)[..., None].expand(-1, -1, ID_DIM))
            e = e + self.role[k](u * (a >= 0)[..., None])
        return F.gelu(self.mix(F.gelu(e)))

    def queries(self, batch, ent):
        return self.encode(batch.q_kind, batch.q_arg[..., None], ent)

    def answer(self, o, batch):
        o = self.point(F.gelu(self.out(o)))                             # B, Q, ID_DIM
        entity = o @ (batch.ids * SCALE).transpose(1, 2)
        return torch.cat([entity, (o @ self.none)[..., None]], -1) / SCALE


class ReadLoop(nn.Module):
    """K weight-tied rounds in which workspaces read the slots."""
    def __init__(self, d, heads, rounds, exchange):
        super().__init__()
        self.heads, self.rounds, self.exchange = heads, rounds, exchange
        self.q = nn.Linear(d, d, bias=False)
        self.k = nn.Linear(d + ID_DIM, d, bias=False)
        self.v = nn.Linear(d + ID_DIM, d, bias=False)
        self.z = nn.Linear(d, d, bias=False)
        self.o = nn.Linear(d, d, bias=False)
        self.gru = Gru(d, d)

    def split(self, x):
        return x.unflatten(-1, (self.heads, -1)).transpose(1, 2)

    def forward(self, z, memory):
        """z: (B, M, d) workspaces; memory: (B, N, d + ID_DIM) slots"""
        k, v = self.split(self.k(memory)), self.v(memory)
        for _ in range(self.rounds):
            said = self.z(z)
            # With exchange, workspace j belongs to slot j and its message travels with that slot.
            values = self.split(v + said if self.exchange else v)
            att = torch.softmax(self.split(self.q(z)) @ k.transpose(-1, -2) / k.shape[-1] ** 0.5, -1)
            read = (att @ values).transpose(1, 2).flatten(2)
            z = self.gru(self.o(read if self.exchange else read + said), z)
        return z


class SlotModel(nn.Module):
    """POTATO-A (shared), POTATO-B (bound) and POTATO-C (unbound workspaces)."""
    def __init__(self, workspace, d=160, heads=4, rounds=8, reads=8, n_unbound=14):
        super().__init__()
        assert workspace in ("shared", "bound", "unbound")
        self.workspace, self.d = workspace, d
        self.io = Interface(d)
        self.role = nn.Parameter(torch.randn(ROLES, d) / d ** 0.5)
        self.init = nn.Linear(ID_DIM, d)
        self.start1, self.start2 = nn.Linear(3 * d + ID_DIM, d), nn.Linear(d, d)
        self.update = ReadLoop(d, heads, rounds, exchange=workspace == "bound")
        self.gate, self.cand = nn.Linear(3 * d + ID_DIM, d), nn.Linear(3 * d + ID_DIM, d)
        self.norm = nn.LayerNorm(d, elementwise_affine=False)
        self.ask = nn.Linear(d, d)
        self.read = ReadLoop(d, heads, reads, exchange=False)
        if workspace == "unbound":
            self.code = nn.Parameter(torch.randn(n_unbound, d))

    def step(self, h, e, role, ent, live):
        """One event. h: (B, N, d); e: (B, d); role: (B, N, d); live: (B, 1, 1)"""
        b, n, d = h.shape
        memory = torch.cat([h, ent], -1)
        if self.workspace == "bound":
            start = torch.cat([e[:, None].expand(-1, n, -1), role, memory], -1)
        elif self.workspace == "shared":
            start = F.pad(e[:, None], (0, 2 * d + ID_DIM))
        else:
            m = self.code.shape[0]
            start = F.pad(torch.cat([e[:, None].expand(-1, m, -1), self.code.expand(b, -1, -1)], -1), (0, d + ID_DIM))
        z = self.update(torch.tanh(self.start2(F.gelu(self.start1(start)))), memory)
        if self.workspace != "bound":
            z = z.mean(1, keepdim=True).expand(-1, n, -1)
        x = torch.cat([memory, role, z], -1)
        new = self.norm(h + torch.sigmoid(self.gate(x)) * torch.tanh(self.cand(x)))
        return torch.where(live, new, h)

    def roles(self, args, n):
        hot = torch.stack([(args[..., k, None] == torch.arange(n, device=args.device))
                           for k in range(ROLES)], -1)                  # B, L, N, ROLES
        return hot.to(self.role.dtype) @ self.role

    def states(self, batch):
        """Slots after the last event."""
        ent = self.io.entities(batch)
        e, role = self.io.encode(batch.kind, batch.args, ent), self.roles(batch.args, ent.shape[1])
        h = self.norm(self.init(ent)).to(e.dtype)
        for t in range(batch.kind.shape[1]):
            h = self.step(h, e[:, t], role[:, t], ent, (t < batch.length)[:, None, None]).to(e.dtype)
        return h, ent

    def forward(self, batch):
        h, ent = self.states(batch)
        z = torch.tanh(self.ask(self.io.queries(batch, ent)))
        # Queries share the loop but cannot see each other: each one is its own workspace.
        return self.io.answer(self.read(z, torch.cat([h, ent], -1)), batch)


def rotate(x, pos):
    """Rotary positions. x: (B, heads, T, c); pos: (B, T)"""
    c = x.shape[-1] // 2
    freq = 10000 ** (-torch.arange(c, device=x.device) / c)
    angle = (pos[..., None] * freq)[:, None]
    a, b = x.chunk(2, -1)
    cos, sin = angle.cos().to(x.dtype), angle.sin().to(x.dtype)
    return torch.cat([a * cos - b * sin, a * sin + b * cos], -1)


class Block(nn.Module):
    def __init__(self, d, heads):
        super().__init__()
        self.heads = heads
        self.n1, self.n2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.qkv, self.o = nn.Linear(d, 3 * d), nn.Linear(d, d)
        self.up, self.down = nn.Linear(d, 4 * d), nn.Linear(4 * d, d)

    def forward(self, x, pos, mask):
        q, k, v = (y.unflatten(-1, (self.heads, -1)).transpose(1, 2) for y in self.qkv(self.n1(x)).chunk(3, -1))
        y = F.scaled_dot_product_attention(rotate(q, pos), rotate(k, pos), v, attn_mask=mask)
        x = x + self.o(y.transpose(1, 2).flatten(2))
        return x + self.down(F.gelu(self.up(self.n2(x))))


def last(out, length):
    return out.gather(1, (length - 1)[:, None, None].expand(-1, 1, out.shape[-1]))[:, 0]


class SequenceGru(nn.Module):
    """A GRU layer over the events; each query then continues from the state after the last event."""
    def __init__(self, d):
        super().__init__()
        self.gru = nn.GRU(d, d, batch_first=True)

    def forward(self, events, queries, length):
        out, _ = self.gru(events)
        b, n, d = queries.shape
        state = last(out, length)[:, None].expand(-1, n, -1).reshape(1, b * n, d).contiguous()
        answer, _ = self.gru(queries.reshape(b * n, 1, d), state)
        return out, answer.reshape(b, n, d)


class GruModel(nn.Module):
    def __init__(self, d=280, layers=2):
        super().__init__()
        self.io = Interface(d)
        self.layers = nn.ModuleList(SequenceGru(d) for _ in range(layers))

    def forward(self, batch):
        ent = self.io.entities(batch)
        x, q = self.io.encode(batch.kind, batch.args, ent), self.io.queries(batch, ent)
        for layer in self.layers:
            x, q = layer(x, q, batch.length)
        return self.io.answer(q, batch)


class TransformerModel(nn.Module):
    """Causal Transformer. With gru=True, a residual GRU layer sits in the middle."""
    max_position = 400                # positions are a random increasing subset of this range

    def __init__(self, d=120, layers=6, heads=4, gru=False):
        super().__init__()
        self.io = Interface(d)
        self.blocks = nn.ModuleList(Block(d, heads) for _ in range(layers))
        self.norm = nn.LayerNorm(d)
        self.gru, self.gru_norm = (SequenceGru(d), nn.LayerNorm(d)) if gru else (None, None)

    def forward(self, batch):
        ent = self.io.entities(batch)
        x, q = self.io.encode(batch.kind, batch.args, ent), self.io.queries(batch, ent)
        (b, t, _), n, dev = x.shape, q.shape[1], x.device
        # Padding sorts to the end, so real events get an increasing random subset of positions.
        pos = torch.rand(b, self.max_position, device=dev).argsort(1)[:, :t + 1].sort(1).values
        pos = torch.cat([pos[:, :t], pos.gather(1, batch.length[:, None]).expand(-1, n)], 1).float()
        real = torch.arange(t, device=dev) < batch.length[:, None]
        mask = torch.eye(t + n, dtype=torch.bool, device=dev).repeat(b, 1, 1)
        causal = torch.ones(t, t, dtype=torch.bool, device=dev).tril()
        mask[:, :t, :t] |= causal & real[:, None]
        mask[:, t:, :t] = real[:, None]                  # queries see events, not each other
        x = torch.cat([x, q], 1)
        for i, block in enumerate(self.blocks):
            if self.gru is not None and i == len(self.blocks) // 2:
                y = self.gru_norm(x)
                x = x + torch.cat(self.gru(y[:, :t], y[:, t:], batch.length), 1)
            x = block(x, pos, mask[:, None])
        return self.io.answer(self.norm(x[:, t:]), batch)


ARMS = {
    "POTATO-A": lambda: SlotModel("shared"),
    "POTATO-B": lambda: SlotModel("bound"),
    "POTATO-C": lambda: SlotModel("unbound"),
    "POTATO-A1": lambda: SlotModel("shared", reads=1),
    "POTATO-B1": lambda: SlotModel("bound", reads=1),
    "POTATO-A-U1": lambda: SlotModel("shared", rounds=1),
    "Transformer": lambda: TransformerModel(),
    "Transformer-L": lambda: TransformerModel(d=384, layers=8, heads=8),
    "GRU": lambda: GruModel(),
    "Transformer+GRU": lambda: TransformerModel(layers=5, gru=True),
}
