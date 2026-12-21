"""Train one arm on final answers only, with checkpoints and exact resume.

uv run python -m potato.train --arm POTATO-A --seed 0 --train data/train.npz --valid data/valid.npz --out runs/x
"""
import argparse
import json
import math
import os
import subprocess
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from .data import MISSING, Dataset
from .models import ARMS
from .world import Kind

QUERY = {int(Kind.Q_LOCATION): "location", int(Kind.Q_CONTAINER): "container", int(Kind.Q_HOLDER): "holder"}


def loss_of(logits, target):
    keep = target != MISSING
    return F.cross_entropy(logits.float()[keep], target[keep])


class LossByQuery:
    """Running cross-entropy per query type. It only reads the logits, so training is unaffected."""
    def __init__(self, device):
        self.kinds = torch.tensor(list(QUERY), device=device)
        self.total = torch.zeros(len(QUERY), device=device)
        self.count = torch.zeros(len(QUERY), device=device)

    @torch.no_grad()
    def add(self, logits, target, q_kind):
        each = F.cross_entropy(logits.detach().float().flatten(0, 1), target.flatten(),
                               ignore_index=MISSING, reduction="none")
        member = (q_kind.flatten() == self.kinds[:, None]) & (target.flatten() != MISSING)
        self.total += (each * member).sum(1)
        self.count += member.sum(1)

    def take(self):
        """Means since the last call, by name."""
        means = (self.total / self.count).tolist()
        self.total.zero_()
        self.count.zero_()
        return {f"train_ce_{name}": m for name, m in zip(QUERY.values(), means)}


def rate(step, cfg):
    """Linear warm-up, then cosine decay to zero."""
    if step < cfg["warmup"]:
        return cfg["lr"] * (step + 1) / cfg["warmup"]
    done = (step - cfg["warmup"]) / max(1, cfg["steps"] - cfg["warmup"])
    return cfg["lr"] * 0.5 * (1 + math.cos(math.pi * done))


def autocast(device):
    return torch.autocast(device, dtype=torch.bfloat16, enabled=device == "cuda")


@torch.no_grad()
def evaluate(model, data, batch=512, seed=0):
    """Metrics by query type, and the per-example correctness of the first three queries."""
    state, cuda = torch.get_rng_state(), torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None
    torch.manual_seed(seed)                       # the Transformer arms draw positions
    gen = torch.Generator(data.device).manual_seed(seed)
    model.eval()
    right, loss, kinds = [], [], []
    for i in range(0, len(data), batch):
        b, target, _ = data.batch(torch.arange(i, min(i + batch, len(data)), device=data.device), gen)
        with autocast(data.device):
            logits = model(b)
        logits = logits[:, :3].float()
        right.append(logits.argmax(-1) == target[:, :3])
        loss.append(F.cross_entropy(logits.flatten(0, 1), target[:, :3].flatten(), reduction="none").view_as(right[-1]))
        kinds.append(b.q_kind[:, :3])
    model.train()
    torch.set_rng_state(state)
    if cuda:
        torch.cuda.set_rng_state_all(cuda)
    right, loss, kinds = (torch.cat(x).cpu() for x in (right, loss, kinds))
    out = {}
    for k, name in QUERY.items():
        out[f"acc_{name}"] = right[kinds == k].float().mean().item()
        out[f"ce_{name}"] = loss[kinds == k].mean().item()
    out["valid_loss"] = loss.mean().item()
    return out, right.numpy()


def save(path, obj):
    tmp = path.with_suffix(".tmp")
    torch.save(obj, tmp)
    os.replace(tmp, path)


def keep(out, model, step, meta):
    """Weights only, for later analysis. Training resumes from last.pt, never from these files."""
    (out / "checkpoints").mkdir(exist_ok=True)
    save(out / "checkpoints" / f"step-{step:06d}.pt", {"model": model.state_dict(), "step": step, "meta": meta})


def revision():
    run = lambda *a: subprocess.run(["git", *a], capture_output=True, text=True).stdout.strip()
    return {"git": run("rev-parse", "HEAD"), "dirty": bool(run("status", "--porcelain", "src"))}


def train(cfg):
    out, dev = Path(cfg["out"]), cfg["device"]
    out.mkdir(parents=True, exist_ok=True)
    data, valid = Dataset(cfg["train"], dev), Dataset(cfg["valid"], dev)
    torch.manual_seed(cfg["seed"])
    torch.set_float32_matmul_precision("high")
    model = ARMS[cfg["arm"]]().to(dev)
    if cfg["compile"]:
        compile_parts(model)
    decay = [p for p in model.parameters() if p.ndim > 1]
    plain = [p for p in model.parameters() if p.ndim <= 1]
    opt = torch.optim.AdamW([{"params": decay, "weight_decay": cfg["wd"]}, {"params": plain, "weight_decay": 0.0}],
                            lr=cfg["lr"], betas=(0.9, 0.98), fused=dev == "cuda")
    # The data stream depends on the seed only, so every arm sees the same batches.
    gen = torch.Generator(dev).manual_seed(1_000_003 * (cfg["seed"] + 1))
    step, spent, ckpt = 0, 0.0, out / "last.pt"
    meta = {**cfg, **revision(), "train_sha256": data.sha256, "valid_sha256": valid.sha256,
            "parameters": sum(p.numel() for p in model.parameters()), "torch": torch.__version__}
    if ckpt.exists():
        s = torch.load(ckpt, map_location="cpu", weights_only=False)
        same = ("arm", "seed", "steps", "lr", "wd", "warmup", "batch", "train_sha256")
        assert all(s["meta"][k] == meta[k] for k in same), "checkpoint belongs to another configuration"
        model.load_state_dict(s["model"])
        opt.load_state_dict(s["opt"])
        gen.set_state(s["gen"])
        torch.set_rng_state(s["cpu"])
        if dev == "cuda":
            torch.cuda.set_rng_state(s["cuda"])
        step, spent = s["step"], s["spent"]
    else:
        (out / "config.json").write_text(json.dumps(meta, indent=1) + "\n")
    log = open(out / "log.jsonl", "a")
    start, running, by_query = time.time() - spent, [], LossByQuery(dev)
    while step < cfg["steps"]:
        b, target, _ = data.batch(torch.randint(len(data), (cfg["batch"],), device=dev, generator=gen), gen)
        for g in opt.param_groups:
            g["lr"] = rate(step, cfg)
        with autocast(dev):
            logits = model(b)
        loss = loss_of(logits, target)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        running.append(loss.detach())
        by_query.add(logits, target, b.q_kind)
        step += 1
        if step in cfg["keep_at"] or (cfg["keep_every"] and step % cfg["keep_every"] == 0):
            keep(out, model, step, meta)
        if step % cfg["every"] == 0 or step == cfg["steps"]:
            metrics, _ = evaluate(model, valid)
            row = {"step": step, "seconds": round(time.time() - start, 1),
                   "train_loss": torch.stack(running).mean().item(),
                   **by_query.take(), **metrics}
            running = []
            log.write(json.dumps(row) + "\n")
            log.flush()
            print(cfg["arm"], json.dumps({k: round(v, 4) for k, v in row.items()}), flush=True)
            save(ckpt, {"model": model.state_dict(), "opt": opt.state_dict(), "gen": gen.get_state(),
                        "cpu": torch.get_rng_state(), "cuda": torch.cuda.get_rng_state() if dev == "cuda" else None,
                        "step": step, "spent": time.time() - start, "meta": meta})
    _, right = evaluate(model, valid)
    np.save(out / "valid_correct.npy", right)
    return model


def compile_parts(model):
    """Compile the repeated part only: one event for slot models, the blocks for Transformers."""
    if hasattr(model, "step"):
        model.step = torch.compile(model.step)
    for block in getattr(model, "blocks", []):
        block.compile()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--arm", choices=list(ARMS), required=True)
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--train", required=True)
    p.add_argument("--valid", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--steps", type=int, default=50_000)
    p.add_argument("--batch", type=int, default=256)
    p.add_argument("--lr", type=float, default=5e-4)
    p.add_argument("--wd", type=float, default=0.01)
    p.add_argument("--warmup", type=int, default=1000)
    p.add_argument("--every", type=int, default=1000)
    p.add_argument("--keep-every", type=int, default=5000, help="keep the weights every N steps; 0 keeps none")
    p.add_argument("--keep-at", type=int, nargs="*", default=[], help="extra steps whose weights are kept")
    p.add_argument("--compile", action="store_true")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    train(vars(p.parse_args()))


if __name__ == "__main__":
    main()
