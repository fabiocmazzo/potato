"""Measure speed, memory and FLOPs of every arm. Run: uv run python -m potato.bench data/x.npz out.json"""
import json
import sys
import time

import torch
from torch.utils.flop_counter import FlopCounterMode

from .data import Dataset
from .models import ARMS
from .train import autocast, compile_parts, loss_of


def bench(name, data, size=256, steps=12, compiled=True):
    torch.cuda.empty_cache()
    torch.manual_seed(0)
    model = ARMS[name]().cuda()
    gen = torch.Generator("cuda").manual_seed(0)
    batch = lambda n: data.batch(torch.randint(len(data), (n,), device="cuda", generator=gen), gen)
    b, _, _ = batch(size)
    with torch.no_grad(), FlopCounterMode(display=False) as count:
        model(b)
    if compiled:
        compile_parts(model)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-4, fused=True)

    def step():
        b, target, _ = batch(size)
        with autocast("cuda"):
            logits = model(b)
        loss_of(logits, target).backward()
        opt.step()
        opt.zero_grad(set_to_none=True)

    begin = time.time()
    for _ in range(4):
        step()
    torch.cuda.synchronize()
    warm = time.time() - begin
    torch.cuda.reset_peak_memory_stats()
    begin = time.time()
    for _ in range(steps):
        step()
    torch.cuda.synchronize()
    train = (time.time() - begin) / steps
    model.eval()
    with torch.no_grad(), autocast("cuda"):
        b, _, _ = batch(size)
        model(b)
        torch.cuda.synchronize()
        begin = time.time()
        for _ in range(3):
            model(b)
        torch.cuda.synchronize()
        infer = (time.time() - begin) / 3
    flops = count.get_total_flops() / size
    return {"parameters": sum(p.numel() for p in model.parameters()),
            "counted_forward_mmacs_per_example": round(flops / 2e6, 1),
            "train_seconds_per_step": round(train, 4), "warmup_seconds": round(warm, 1),
            "inference_ms_per_example": round(1e3 * infer / size, 4),
            "peak_train_memory_gb": round(torch.cuda.max_memory_allocated() / 2 ** 30, 2),
            "hours_for_50k_steps": round(train * 50_000 / 3600, 2)}


if __name__ == "__main__":
    data, rows = Dataset(sys.argv[1], "cuda"), {}
    torch.set_float32_matmul_precision("high")
    for name in ARMS:
        for compiled in (False, True):
            key = f"{name}{'/compiled' if compiled else ''}"
            try:
                rows[key] = bench(name, data, compiled=compiled)
            except torch.OutOfMemoryError:
                rows[key] = {"error": "out of memory"}
            print(key, json.dumps(rows[key]), flush=True)
    with open(sys.argv[2], "w") as f:
        json.dump({"gpu": torch.cuda.get_device_name(), "torch": torch.__version__, "batch": 256, "arms": rows}, f, indent=1)
        f.write("\n")
