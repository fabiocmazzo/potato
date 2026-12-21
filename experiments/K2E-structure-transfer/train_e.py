"""One K2-E run. Same data, model, schedule and measures as K2, whose files are imported and not changed. New here:
3,000 steps in phase 1, and the symbolic questions are asked again during phase 2 (retention).

uv run --group x001 python experiments/K2E-structure-transfer/train_e.py --arm BIND --seed 1 --out runs/K2E/BIND-s1
"""
import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).parents[2]
K2 = ROOT / "experiments/K2-structure-transfer"
sys.path.insert(0, str(K2))
import train as T  # noqa: E402
from data import Windows, phase1, phase2  # noqa: E402
from model import LM, SYMBOL, TEXT  # noqa: E402
from probes import score_natural, score_pairs  # noqa: E402

PROTOCOL = ROOT / "docs/kindergarten/k2e-protocol.md"
RETENTION = (10, 25, 50, 100) + T.EVALS2                  # plus step 0


def retention(model, symbols, held, device):
    """Symbolic questions answered by the current blocks with the symbol embeddings of the end of phase 1. Phase 2
    gives those embeddings no gradient, but weight decay shrinks them. The weights are put back afterwards."""
    w = model.embed.weight
    with torch.no_grad():
        now = w[SYMBOL[0]:SYMBOL[1]].detach().clone()
        w[SYMBOL[0]:SYMBOL[1]] = symbols
        res = {s: T.answer_questions(model, q, device) for s, q in held.items()}
        w[SYMBOL[0]:SYMBOL[1]] = now
    return res


def main():
    from tokenizers import Tokenizer
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", choices=("BIND", "BROKEN", "TEXT"), required=True)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--p1_steps", type=int, default=3000)
    ap.add_argument("--p2_steps", type=int, default=3000)
    ap.add_argument("--batch", type=int, default=64)
    a = ap.parse_args()
    text, sym, probes = ROOT / "data/tinystories", ROOT / "data/K2/sym", ROOT / "data/K2/probes"
    out = Path(a.out)
    if (out / "done.json").exists():
        print("already done", out)
        return
    if (out / "log.jsonl").exists():
        sys.exit(f"{out} holds an unfinished run; rename it before starting again")
    out.mkdir(parents=True, exist_ok=True)
    T.wait_for_mains()
    device = torch.device("cuda")
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.manual_seed(a.seed)
    model = LM().to(device)
    start = model.embed.weight[TEXT[0]:TEXT[1]].detach().clone()
    hashes = {p.name: hashlib.sha256(p.read_bytes()).hexdigest()
              for p in (PROTOCOL, Path(__file__), *(K2 / f"{m}.py" for m in ("train", "data", "model", "probes")))}
    (out / "config.json").write_text(json.dumps({**vars(a), "lr": T.LR, "min_lr": T.MIN_LR, "warmup": T.WARMUP, "wd": T.WD,
                                                 "sha256": hashes}, indent=1))
    run = torch.compile(model)
    f, t0 = open(out / "log.jsonl", "a"), time.time()

    def log(row):
        row = {**row, "t": round(time.time() - t0, 1)}
        print(json.dumps(row), flush=True)
        f.write(json.dumps(row) + "\n")
        f.flush()

    def save(name):
        torch.save({"model": model.state_dict(), "arm": a.arm, "seed": a.seed}, out / f"{name}.pt")

    symbolic = a.arm != "TEXT"
    ids = SYMBOL if symbolic else TEXT
    held = {s: T.questions(sym, s) for s in ("bind", "broken")} if symbolic else {}

    def at1(step):
        if symbolic and (step % 500 == 0 or step == a.p1_steps):
            model.eval()
            log({"phase": 1, "step": step, "questions": {s: T.answer_questions(model, q, device) for s, q in held.items()}})
            model.train()
    T.phase(model, run, phase1(a.arm, text, sym), ids, a.seed, 1, a.p1_steps, a.batch, device, log, at1)
    if symbolic:
        with torch.no_grad():
            model.embed.weight[TEXT[0]:TEXT[1]] = start
    symbols = model.embed.weight[SYMBOL[0]:SYMBOL[1]].detach().clone()
    save("end-of-phase1")

    tok = Tokenizer.from_file(str(text / "tokenizer.json"))
    pairs = [json.loads(x) for x in open(probes / "pairs.jsonl")]
    natural = [json.loads(x) for x in open(probes / "natural.jsonl")]
    valid = Windows(text / "valid.bin", np.load(text / "valid.starts.npy"), 512)
    marks = {s for s in T.EVALS2 if s < a.p2_steps} | {a.p2_steps}

    def at2(step):
        if symbolic and (step in RETENTION or step in (0, a.p2_steps)):
            model.eval()
            log({"phase": 2, "step": step, "retention": retention(model, symbols, held, device)})
            model.train()
        if step in marks:
            model.eval()
            log({"phase": 2, "step": step, "valid_loss": T.text_loss(model, valid, device),
                 "pairs": score_pairs(model, pairs, tok, device), "natural": score_natural(model, natural, device)})
            model.train()
            save(f"step-{step:05d}")
    at2(0)
    T.phase(model, run, phase2(text), TEXT, a.seed, 2, a.p2_steps, a.batch, device, log, at2)
    (out / "done.json").write_text(json.dumps({"arm": a.arm, "seed": a.seed, "seconds": time.time() - t0}))


if __name__ == "__main__":
    main()
