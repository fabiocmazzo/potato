"""One K2 run: phase 1 (BIND, BROKEN, TEXT, or nothing), then the same TinyStories phase for every arm.

uv run --group x001 python experiments/K2-structure-transfer/train.py --arm BIND --seed 1 --out runs/K2/BIND-s1
Stage A: add --only_phase1. Do not start any run before the user approves it.
"""
import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).parent))
import symbolic_checker as checker  # noqa: E402
from data import ARMS, Windows, batches, phase1, phase2  # noqa: E402
from model import LM, SYMBOL, TEXT, loss_of  # noqa: E402
from probes import score_natural, score_pairs  # noqa: E402

LR, MIN_LR, WARMUP, WD = 1e-3, 1e-4, 200, 0.1
EVALS2 = (200, 400, 800, 1200, 1600, 2000, 2400, 2600, 2800, 3000)


def wait_for_mains(root="/sys/class/power_supply"):
    """Pause on battery: a run drains it until the system suspends and loses the GPU (it happened twice in K1)."""
    mains = [d / "online" for d in Path(root).glob("*") if (d / "type").read_text().strip() == "Mains"]
    warned = False
    while mains and not any(m.read_text().strip() == "1" for m in mains):
        if not warned:
            print("!! on battery: training paused until the charger is connected", flush=True)
        warned = True
        time.sleep(5)


def rate(step, steps):
    if step < WARMUP:
        return LR * (step + 1) / WARMUP
    return MIN_LR + (LR - MIN_LR) * 0.5 * (1 + math.cos(math.pi * (step - WARMUP) / max(1, steps - WARMUP)))


def optimizer(model):
    decay = [p for p in model.parameters() if p.dim() >= 2]
    other = [p for p in model.parameters() if p.dim() < 2]
    return torch.optim.AdamW([{"params": decay, "weight_decay": WD}, {"params": other, "weight_decay": 0}],
                             lr=LR, betas=(0.9, 0.95), fused=next(model.parameters()).is_cuda)


def phase(model, run, windows, ids, seed, number, steps, batch, device, log, at, every=50):
    """One stage with its own optimizer and schedule. at(step) is called after every step."""
    opt = optimizer(model)
    t0, seen = time.time(), 0
    for step, x in enumerate(batches(windows, seed, number, steps, batch), start=1):
        for g in opt.param_groups:
            g["lr"] = rate(step - 1, steps)
        with torch.autocast(device.type, torch.bfloat16, enabled=device.type == "cuda"):
            loss = loss_of(run, x.to(device, non_blocking=True), ids)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        seen += x.shape[0] * (x.shape[1] - 1)
        if step % every == 0:
            wait_for_mains()
            log({"phase": number, "step": step, "loss": loss.item(), "grad_norm": norm.item(),
                 "tokens_per_s": seen / (time.time() - t0)})
            t0, seen = time.time(), 0
        at(step)


def questions(sym, stream):
    """Every held-out story of a stream with the positions of its answers."""
    ids = np.fromfile(Path(sym) / f"valid-{stream}.bin", dtype=np.uint16).astype(np.int64)
    starts = np.load(Path(sym) / "valid.starts.npy").tolist() + [len(ids)]
    out = []
    for a, b in zip(starts, starts[1:]):
        s = ids[a:b].tolist()
        out.append((s, [(v, args_at) for v, args_at in ((v, i + 2) for v, i, _ in checker.parse(s)
                                                       if v in ("WHO", "WHERE", "WHAT"))]))
    return out


@torch.no_grad()
def answer_questions(model, stories, device, batch=128):
    """Accuracy of the stated answer, among all 256 symbolic ids, by question type."""
    hit = {}
    for s in range(0, len(stories), batch):
        part = stories[s:s + batch]
        x = torch.zeros(len(part), max(len(t) for t, _ in part), dtype=torch.long)
        for r, (t, _) in enumerate(part):
            x[r, :len(t)] = torch.tensor(t)
        with torch.autocast(device.type, torch.bfloat16, enabled=device.type == "cuda"):
            best = model(x.to(device), SYMBOL).argmax(-1).cpu() + SYMBOL[0]
        for r, (t, qs) in enumerate(part):
            for v, i in qs:
                hit.setdefault(v, []).append(int(best[r, i - 1]) == t[i])
    res = {v: float(np.mean(h)) for v, h in hit.items()}
    res["all"] = float(np.mean([y for h in hit.values() for y in h]))
    return res


@torch.no_grad()
def text_loss(model, valid, device, n=16, b=64):
    rng, total = np.random.default_rng(12345), 0.0
    for _ in range(n):
        with torch.autocast(device.type, torch.bfloat16, enabled=device.type == "cuda"):
            total += loss_of(model, valid.batch(rng, b).to(device), TEXT).item()
    return total / n


def main():
    from tokenizers import Tokenizer
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", choices=ARMS, required=True)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--text", default="data/tinystories")
    ap.add_argument("--sym", default="data/K2/sym")
    ap.add_argument("--probes", default="data/K2/probes")
    ap.add_argument("--p1_steps", type=int, default=1000)
    ap.add_argument("--p2_steps", type=int, default=3000)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--only_phase1", action="store_true", help="stage A: manipulation check")
    a = ap.parse_args()
    out = Path(a.out)
    if (out / "done.json").exists():
        print("already done", out)
        return
    if (out / "log.jsonl").exists():
        sys.exit(f"{out} holds an unfinished run; rename it before starting again")
    out.mkdir(parents=True, exist_ok=True)
    wait_for_mains()
    device = torch.device("cuda")
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.manual_seed(a.seed)
    model = LM().to(device)
    start = model.embed.weight[TEXT[0]:TEXT[1]].detach().clone()
    (out / "config.json").write_text(json.dumps({**vars(a), "lr": LR, "min_lr": MIN_LR, "warmup": WARMUP, "wd": WD,
                                                 "parameters": sum(p.numel() for p in model.parameters())}, indent=1))
    run = torch.compile(model)
    f = open(out / "log.jsonl", "a")

    def log(row):
        print(json.dumps(row), flush=True)
        f.write(json.dumps(row) + "\n")
        f.flush()

    def save(name):
        torch.save({"model": model.state_dict(), "arm": a.arm, "seed": a.seed}, out / f"{name}.pt")

    if a.arm != "NONE":
        ids = TEXT if a.arm == "TEXT" else SYMBOL
        held = {s: questions(a.sym, s) for s in ("bind", "broken")} if ids == SYMBOL else {}

        def at1(step):
            if held and (step % 100 == 0 or step == a.p1_steps):
                model.eval()
                log({"phase": 1, "step": step, "questions": {s: answer_questions(model, q, device) for s, q in held.items()}})
                model.train()
        phase(model, run, phase1(a.arm, a.text, a.sym), ids, a.seed, 1, a.p1_steps, a.batch, device, log, at1)
        if ids == SYMBOL:                                # weight decay touched the text embeddings: put them back
            with torch.no_grad():
                model.embed.weight[TEXT[0]:TEXT[1]] = start
        save("end-of-phase1")

    if not a.only_phase1:
        tok = Tokenizer.from_file(str(Path(a.text) / "tokenizer.json"))
        pairs = [json.loads(x) for x in open(Path(a.probes) / "pairs.jsonl")]
        natural = [json.loads(x) for x in open(Path(a.probes) / "natural.jsonl")]
        valid = Windows(Path(a.text) / "valid.bin", np.load(Path(a.text) / "valid.starts.npy"), 512)
        marks = {s for s in EVALS2 if s < a.p2_steps} | {a.p2_steps}

        def at2(step):
            if step in marks:
                model.eval()
                log({"phase": 2, "step": step, "valid_loss": text_loss(model, valid, device),
                     "pairs": score_pairs(model, pairs, tok, device), "natural": score_natural(model, natural, device)})
                model.train()
                save(f"step-{step:05d}")
        phase(model, run, phase2(a.text), TEXT, a.seed, 2, a.p2_steps, a.batch, device, log, at2)
    (out / "done.json").write_text(json.dumps({"arm": a.arm, "seed": a.seed}))


if __name__ == "__main__":
    main()
