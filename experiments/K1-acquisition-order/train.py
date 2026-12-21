"""Train one K1 run: phase D in a given order, then the identical phase C; evaluate probes at every checkpoint.

uv run python experiments/K1-acquisition-order/train.py --data data/K1/pilot-g1 --world main --rate r05 \
    --condition M --init 1 --order 1 --lr 1e-3 --out runs/K1-pilot/main-r05-M-i1-o1-lr1e-3

world: main, N or F. condition: M, RE or ER (RE and ER only after the protocol freeze; N and F use M).
"""
import argparse
import json
import math
import random
import sys
import time
from array import array
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).parent))
from generate import orders, render_main, sample_skeleton  # noqa: E402
from model import GPT  # noqa: E402

CONTEXT = 256
C_FRACTIONS = [0.01, 0.02, 0.05, 0.10, 0.20]         # checkpoints within C, as a fraction of D's steps


def load_set(data, name, vocab):
    """Token ids of every story in a set, cached as .npy (flat ids + offsets)."""
    cache = data / f"{name}.ids.npz"
    if cache.exists():
        z = np.load(cache)
        return z["ids"], z["offsets"]
    idx = {w: i for i, w in enumerate(vocab)}
    flat, ends = array("H"), array("q", [0])           # line by line: a 6M-story set does not fit as a list
    with open(data / f"{name}.txt") as f:
        for line in f:
            flat.extend([idx[t] for t in line.split()])
            ends.append(len(flat))
    ids, offsets = np.frombuffer(flat, dtype=np.uint16), np.frombuffer(ends, dtype=np.int64)
    np.savez(cache, ids=ids, offsets=offsets)
    return ids, offsets


def stream(ids, offsets, order, eot):
    """The stories in this order, each followed by <eot>, as one token stream."""
    order = np.asarray(order, dtype=np.int64)
    s = np.full(int((offsets[order + 1] - offsets[order]).sum()) + len(order), eot, dtype=np.int32)
    pos = 0
    for i in order:
        a, b = offsets[i], offsets[i + 1]
        s[pos:pos + b - a] = ids[a:b]
        pos += b - a + 1
    n = (len(s) - 1) // CONTEXT
    return torch.from_numpy(s[:n * CONTEXT + 1])


def windows(s, start, count):
    """Windows start .. start+count-1 of a token stream: inputs and targets."""
    x = torch.stack([s[(start + k) * CONTEXT:(start + k + 1) * CONTEXT] for k in range(count)])
    y = torch.stack([s[(start + k) * CONTEXT + 1:(start + k + 1) * CONTEXT + 1] for k in range(count)])
    return x.long(), y.long()


# --- evaluation --------------------------------------------------------------------------------------------------

def load_probes(data, vocab):
    idx = {w: i for i, w in enumerate(vocab)}
    probes = [json.loads(x) for x in (data / "probes.jsonl").read_text().splitlines()]
    for r in probes:
        r["ctx_ids"] = [idx[t] for t in r["context"].split()]
        r["twin_ids"] = [idx[t] for t in r["twin"].split()]
        r["exc_id"], r["def_id"] = idx[r["exc"]], idx[r["default"]]
    return probes


@torch.no_grad()
def last_logits(model, seqs, device, batch=512):
    out = []
    for i in range(0, len(seqs), batch):
        chunk = seqs[i:i + batch]
        width = max(len(s) for s in chunk)
        x = torch.zeros(len(chunk), width, dtype=torch.long)
        for j, s in enumerate(chunk):
            x[j, :len(s)] = torch.tensor(s)
        with torch.autocast(device.type, torch.bfloat16):
            logits = model(x.to(device)).float()
        last = torch.tensor([len(s) - 1 for s in chunk], device=device)
        out.append(logits[torch.arange(len(chunk), device=device), last].log_softmax(-1).cpu())
    return torch.cat(out)


def evaluate_probes(model, probes, device):
    """p = P(exc) / (P(exc) + P(def)) for every probe and its twin; per-item arrays and per-type summaries."""
    lp = last_logits(model, [r["ctx_ids"] for r in probes], device)
    lt = last_logits(model, [r["twin_ids"] for r in probes], device)
    exc = torch.tensor([r["exc_id"] for r in probes])
    dfl = torch.tensor([r["def_id"] for r in probes])
    rows = torch.arange(len(probes))

    def p_of(lsm):
        a, b = lsm[rows, exc], lsm[rows, dfl]
        return torch.sigmoid(a - b).numpy(), torch.logsumexp(torch.stack([a, b]), 0).exp().numpy()

    p, mass = p_of(lp)
    pt, _ = p_of(lt)
    summary = {}
    for t in sorted({r["type"] for r in probes}):
        sel = np.array([r["type"] == t for r in probes])
        ans = [r["answer"] for r in probes if r["type"] == t]
        s = {"p": float(p[sel].mean()), "p_twin": float(pt[sel].mean()),
             "effect_pp": float((p[sel] - pt[sel]).mean() * 100), "outcome_mass": float(mass[sel].mean())}
        if ans[0] is not None:
            want_exc = np.array([a == "exc" for a in ans])
            s["accuracy"] = float(((p[sel] > 0.5) == want_exc).mean())
        summary[t] = s
    x, xi = summary.get("X"), summary.get("XI")
    if x and xi and abs(x["effect_pp"]) > 1e-9:
        summary["kappa"] = xi["effect_pp"] / x["effect_pp"]
    return summary, p, pt


def validation_sets(seed, vocab, n=2000):
    """Held-out stories rendered as rule stories (N style) and all as exception stories."""
    idx = {w: i for i, w in enumerate(vocab)}
    rng = random.Random(f"{seed}-validation")
    sks = [sample_skeleton(rng) for _ in range(n)]
    return {"rule": [[idx[t] for t in render_main(sk, False)] for sk in sks],
            "exception": [[idx[t] for t in render_main(sk, True)] for sk in sks]}


@torch.no_grad()
def story_loss(model, stories, eot, device, batch=256):
    total, count = 0.0, 0
    for i in range(0, len(stories), batch):
        chunk = [[eot] + s + [eot] for s in stories[i:i + batch]]
        width = max(len(s) for s in chunk)
        x = torch.zeros(len(chunk), width, dtype=torch.long)
        mask = torch.zeros(len(chunk), width - 1)
        for j, s in enumerate(chunk):
            x[j, :len(s)] = torch.tensor(s)
            mask[j, :len(s) - 1] = 1
        x = x.to(device)
        with torch.autocast(device.type, torch.bfloat16):
            logits = model(x[:, :-1]).float()
        nll = F.cross_entropy(logits.transpose(1, 2), x[:, 1:], reduction="none").cpu()
        total += float((nll * mask).sum())
        count += int(mask.sum())
    return total / count


def wait_for_mains(root="/sys/class/power_supply"):
    """Pause while the machine runs on battery: a training run drains it until the system suspends and loses the GPU."""
    mains = [d / "online" for d in Path(root).glob("*") if (d / "type").read_text().strip() == "Mains"]
    warned = False
    while mains and not any(m.read_text().strip() == "1" for m in mains):
        if not warned:
            print("!! on battery: training paused until the charger is connected", flush=True)
        warned = True
        time.sleep(5)
    if warned:
        print("charger connected: training resumed", flush=True)


# --- training ----------------------------------------------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--world", choices=("main", "N", "F"), required=True)
    ap.add_argument("--rate", choices=("r01", "r05"), required=True)
    ap.add_argument("--condition", choices=("M", "RE", "ER"), default="M")
    ap.add_argument("--init", type=int, required=True)
    ap.add_argument("--order", type=int, required=True)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--warmup", type=int, default=100)
    ap.add_argument("--weight_decay", type=float, default=0.1)
    ap.add_argument("--out", required=True)
    ap.add_argument("--d_marks", type=int, default=10, help="evenly spaced checkpoints within D")
    ap.add_argument("--max_steps", type=int, default=0, help="stop early (smoke tests only)")
    a = ap.parse_args()
    if a.condition != "M" and a.world != "main":
        sys.exit("N and F use the M order only")
    out = Path(a.out)
    if (out / "done.json").exists():
        print("already done", out)
        return
    out.mkdir(parents=True, exist_ok=True)
    data = Path(a.data)
    manifest = json.loads((data / "manifest.json").read_text())
    vocab = (data / "vocab.txt").read_text().split("\n")[:-1]
    eot = vocab.index("<eot>")
    device = torch.device("cuda")

    world = {"main": f"main-{a.rate}", "N": "N", "F": f"F-{a.rate}"}[a.world]
    d_ids, d_off = load_set(data, f"D-{world}", vocab)
    c_ids, c_off = load_set(data, f"C-{world}", vocab)
    exc = json.loads((data / f"D-exceptions-{a.rate}.json").read_text())
    order = orders(len(d_off) - 1, exc, a.order)[a.condition]
    np.save(out / "order.npy", np.array(order, dtype=np.int32))
    sd = stream(d_ids, d_off, order, eot)
    sc = stream(c_ids, c_off, range(len(c_off) - 1), eot)
    d_steps = (len(sd) - 1) // CONTEXT // a.batch
    c_steps_avail = (len(sc) - 1) // CONTEXT // a.batch
    marks = {round(k / a.d_marks * d_steps): f"D{round(100 * k / a.d_marks):03d}" for k in range(1, a.d_marks + 1)}
    for f in C_FRACTIONS:
        marks[d_steps + min(round(f * d_steps), c_steps_avail)] = f"C{round(f * 100):03d}"
    total = max(marks)
    cfg = {**vars(a), "d_steps": d_steps, "c_steps": total - d_steps, "c_steps_available": c_steps_avail,
           "marks": {str(k): v for k, v in sorted(marks.items())}, "generator": manifest["sha256"]}
    (out / "config.json").write_text(json.dumps(cfg, indent=1))

    torch.manual_seed(a.init)
    model = GPT(len(vocab), context=CONTEXT).to(device)
    decay = [p for p in model.parameters() if p.dim() >= 2]
    no_decay = [p for p in model.parameters() if p.dim() < 2]
    opt = torch.optim.AdamW([{"params": decay, "weight_decay": a.weight_decay},
                             {"params": no_decay, "weight_decay": 0.0}], lr=a.lr, betas=(0.9, 0.95), fused=True)
    probes = load_probes(data, vocab)
    val = validation_sets(manifest["seed"], vocab)
    wait_for_mains()
    log = open(out / "log.jsonl", "a")
    t0, tokens = time.time(), 0
    model.train()
    for step in range(1, total + 1):
        if a.max_steps and step > a.max_steps:
            break
        lr = a.lr * min(1.0, step / a.warmup)
        for g in opt.param_groups:
            g["lr"] = lr
        if step <= d_steps:
            x, y = windows(sd, (step - 1) * a.batch, a.batch)
        else:
            x, y = windows(sc, (step - d_steps - 1) * a.batch, a.batch)
        x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
        with torch.autocast("cuda", torch.bfloat16):
            loss = F.cross_entropy(model(x).float().view(-1, len(vocab)), y.view(-1))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        gn = float(torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0))
        opt.step()
        tokens += x.numel()
        if step % 50 == 0:
            wait_for_mains()
            log.write(json.dumps({"step": step, "loss": float(loss.detach()), "grad_norm": gn, "lr": lr,
                                  "tokens_per_s": tokens / (time.time() - t0)}) + "\n")
            log.flush()
        if step in marks:
            model.eval()
            summary, p, pt = evaluate_probes(model, probes, device)
            losses = {k: story_loss(model, v, eot, device) for k, v in val.items()}
            name = marks[step]
            torch.save({"model": model.state_dict(), "step": step, "cfg": cfg}, out / f"{name}.pt")
            if step == d_steps:
                torch.save(opt.state_dict(), out / "optimizer-end-of-D.pt")
            np.savez_compressed(out / f"{name}.probes.npz", p=p, p_twin=pt)
            row = {"mark": name, "step": step, "valid_loss": losses, "probes": summary,
                   "elapsed_s": time.time() - t0}
            with open(out / "evals.jsonl", "a") as f:
                f.write(json.dumps(row) + "\n")
            print(name, step, json.dumps({k: round(v.get("accuracy", v["p"]), 3)
                                          for k, v in summary.items() if isinstance(v, dict)}), flush=True)
            model.train()
    if not a.max_steps:
        (out / "done.json").write_text(json.dumps({"elapsed_s": time.time() - t0, "steps": total}))


if __name__ == "__main__":
    main()
