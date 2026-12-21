"""Train POTATO-B-LM on TinyStories. Every checkpoint is kept; a run resumes from its latest one.

uv run --group x001 python experiments/X001-tinystories/train.py --data data/tinystories --out runs/x001-s100
"""
import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).parent))
from arches import build, extras, modes  # noqa: E402


class Windows:
    """Windows of context + 1 tokens that start at the beginning of a story."""
    def __init__(self, data, split, context):
        self.tokens = np.memmap(Path(data) / f"{split}.bin", dtype=np.uint16, mode="r")
        starts = np.load(Path(data) / f"{split}.starts.npy")
        self.starts = starts[starts + context + 1 <= len(self.tokens)]
        self.context = context

    def batch(self, rng, b, device):
        s = rng.choice(self.starts, b)
        x = np.stack([self.tokens[i:i + self.context + 1] for i in s]).astype(np.int64)
        return torch.from_numpy(x).to(device, non_blocking=True)


def rate(step, cfg):
    if step < cfg["warmup"]:
        return cfg["lr"] * (step + 1) / cfg["warmup"]
    done = (step - cfg["warmup"]) / max(1, cfg["steps"] - cfg["warmup"])
    return cfg["min_lr"] + (cfg["lr"] - cfg["min_lr"]) * 0.5 * (1 + math.cos(math.pi * done))


def loss_of(model, x, **kw):
    logits = model(x[:, :-1], **kw)
    return F.cross_entropy(logits.float().flatten(0, 1), x[:, 1:].flatten())


@torch.no_grad()
def evaluate(model, valid, device, batches=16, b=64):
    model.eval()
    rng = np.random.default_rng(12345)
    gen = torch.Generator(device=device).manual_seed(12345)
    out = {}
    xs = [valid.batch(rng, b, device) for _ in range(batches)]
    for mode in modes(model):
        total = 0.0
        for x in xs:
            with torch.autocast(device.type, torch.bfloat16):
                total += loss_of(model, x, slots=mode, generator=gen).item()
        out[f"valid_{mode}"] = total / batches
    model.train()
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--seed", type=int, default=100)
    p.add_argument("--arch", default="b-lm", choices=("b-lm", "b-lm-bias", "b-lm-bias-only"))
    p.add_argument("--steps", type=int, default=10_000)
    p.add_argument("--batch", type=int, default=64)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--eval_every", type=int, default=500)
    p.add_argument("--save_every", type=int, default=1000)
    p.add_argument("--no_compile", action="store_true")
    p.add_argument("--bench", type=int, default=0, help="time this many steps and stop, saving nothing")
    a = p.parse_args()
    cfg = dict(steps=a.steps, batch=a.batch, lr=a.lr, min_lr=a.lr / 10, warmup=500, wd=0.1, seed=a.seed,
               context=512, arch=a.arch)

    device = torch.device("cuda")
    torch.backends.cuda.matmul.allow_tf32 = True
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(a.seed)
    model = build(cfg["arch"], context=cfg["context"]).to(device)
    decay = [p for n, p in model.named_parameters() if p.dim() >= 2]
    other = [p for n, p in model.named_parameters() if p.dim() < 2]
    opt = torch.optim.AdamW([{"params": decay, "weight_decay": cfg["wd"]}, {"params": other, "weight_decay": 0}],
                            lr=cfg["lr"], betas=(0.9, 0.95), fused=True)
    train, valid = Windows(a.data, "train", cfg["context"]), Windows(a.data, "valid", cfg["context"])
    rng = np.random.default_rng(a.seed)

    step = 0
    saved = sorted(out.glob("step-*.pt"))
    if saved and not a.bench:
        ck = torch.load(saved[-1], map_location=device, weights_only=False)
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["opt"])
        rng.bit_generator.state = ck["rng"]
        torch.set_rng_state(ck["torch_rng"])
        torch.cuda.set_rng_state(ck["cuda_rng"])
        step = ck["step"]
        print("resumed at", step, flush=True)
    else:
        (out / "config.json").write_text(json.dumps(
            dict(cfg, parameters=sum(p.numel() for p in model.parameters())), indent=1))
    run = model if a.no_compile else torch.compile(model)
    log = open(out / "log.jsonl", "a")

    t0, seen = time.time(), 0
    while step < cfg["steps"]:
        for g in opt.param_groups:
            g["lr"] = rate(step, cfg)
        x = train.batch(rng, cfg["batch"], device)
        with torch.autocast("cuda", torch.bfloat16):
            loss = loss_of(run, x)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        step += 1
        seen += x.shape[0] * cfg["context"]
        if a.bench:
            if step == 20:
                torch.cuda.synchronize()
                t0, seen = time.time(), 0
            if step == 20 + a.bench:
                torch.cuda.synchronize()
                dt = time.time() - t0
                print(json.dumps({"bench_steps": a.bench, "s_per_step": dt / a.bench, "tokens_per_s": seen / dt,
                                  "hours_for_10k": dt / a.bench * 10_000 / 3600,
                                  "gpu": torch.cuda.get_device_name(),
                                  "max_mem_gb": torch.cuda.max_memory_allocated() / 2**30}), flush=True)
                return
            continue
        if step % 50 == 0:
            dt = time.time() - t0
            row = {"step": step, "loss": loss.item(), "grad_norm": norm.item(), "lr": rate(step, cfg),
                   "tokens_per_s": seen / dt, **extras(model)}
            if step % a.eval_every == 0:
                row.update(evaluate(model, valid, device))
            t0, seen = time.time(), 0
            print(json.dumps(row), flush=True)
            log.write(json.dumps(row) + "\n")
            log.flush()
        if step % a.save_every == 0 or step == cfg["steps"]:
            torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "step": step, "cfg": cfg,
                        "rng": rng.bit_generator.state, "torch_rng": torch.get_rng_state(),
                        "cuda_rng": torch.cuda.get_rng_state()}, out / f"step-{step:06d}.pt.part")
            (out / f"step-{step:06d}.pt.part").rename(out / f"step-{step:06d}.pt")


if __name__ == "__main__":
    main()
