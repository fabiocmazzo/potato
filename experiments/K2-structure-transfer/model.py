"""K2 model: X001's six Transformer blocks without the slot memory, over TinyStories' 4096 tokens plus the 256
reserved ids. Same initialization as X001."""
import torch
import torch.nn.functional as F
from torch import nn

from potato.models import Block

TEXT, SYMBOL = (0, 4096), (4096, 4352)


class LM(nn.Module):
    def __init__(self, vocab=4352, d=256, heads=4, layers=6, context=512):
        super().__init__()
        self.embed = nn.Embedding(vocab, d)
        self.blocks = nn.ModuleList(Block(d, heads) for _ in range(layers))
        self.norm = nn.LayerNorm(d)
        nn.init.normal_(self.embed.weight, std=0.02)
        self.register_buffer("causal", torch.ones(context, context, dtype=torch.bool).tril(), persistent=False)

    def forward(self, idx, ids=TEXT):
        """Logits over the ids of one vocabulary only: a stage never trains the other's output."""
        b, t = idx.shape
        pos = torch.arange(t, device=idx.device).expand(b, -1).float()
        x = self.embed(idx)
        for block in self.blocks:
            x = block(x, pos, self.causal[:t, :t])
        return F.linear(self.norm(x), self.embed.weight[ids[0]:ids[1]])


def loss_of(model, x, ids):
    logits = model(x[:, :-1], ids)
    return F.cross_entropy(logits.float().flatten(0, 1), (x[:, 1:] - ids[0]).flatten())
