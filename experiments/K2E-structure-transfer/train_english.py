"""One ENGLISH run: phase 1 on the translated BIND stories, then the same phase 2 as every K2-E arm.

uv run --group x001 python experiments/K2E-structure-transfer/train_english.py --seed 1 --out runs/K2E/ENGLISH-s1
Do not start it before the user approves it.
"""
import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

import english_checker as ec
from train_e import K2, LM, ROOT, TEXT, T, Windows, phase2, score_natural, score_pairs
from probes import NAMES, PLACES, THINGS  # noqa: E402  (K2; train_e puts its folder on the path)

DATA, PROTOCOL = ROOT / "data/K2E/english", ROOT / "docs/kindergarten/k2e-english-protocol.md"
EARLY = (0, 50, 100)                                      # pairs are also scored here, before and as TinyStories starts
ANSWERS = {"WHO": NAMES, "WHERE": PLACES, "WHAT": THINGS}


def questions(tok):
    ids = np.fromfile(DATA / "valid.bin", dtype=np.uint16).astype(np.int64)
    starts = np.load(DATA / "valid.starts.npy").tolist() + [len(ids)]
    out = []
    for a, b in zip(starts, starts[1:]):
        s, q = ec.questions(tok.decode(ids[a:b - 1].tolist()), tok)
        assert s == ids[a:b - 1].tolist()
        out.append((s, q))
    return out


@torch.no_grad()
def answer(model, stories, tok, device, batch=128):
    """Accuracy of the stated answer: among all text tokens ("all"), and among the words of its type ("of_type")."""
    words = {v: torch.tensor([tok.encode(" " + w).ids[0] for w in ws]) for v, ws in ANSWERS.items()}
    hit, typed = {}, []
    for s in range(0, len(stories), batch):
        part = stories[s:s + batch]
        x = torch.zeros(len(part), max(len(t) for t, _ in part), dtype=torch.long)
        for r, (t, _) in enumerate(part):
            x[r, :len(t)] = torch.tensor(t)
        spots = [(r, i - 1, v, t[i]) for r, (t, qs) in enumerate(part) for v, i in qs]
        if not spots:
            continue
        with torch.autocast(device.type, torch.bfloat16, enabled=device.type == "cuda"):
            y = model(x.to(device))
        y = y[torch.tensor([p[0] for p in spots]), torch.tensor([p[1] for p in spots])].float().cpu()
        for row, (_, _, v, right) in zip(y, spots):
            hit.setdefault(v, []).append(int(row.argmax()) == right)
            typed.append(int(words[v][row[words[v]].argmax()]) == right)
    return {**{v: float(np.mean(h)) for v, h in hit.items()}, "all": float(np.mean([z for h in hit.values() for z in h])),
            "of_type": float(np.mean(typed))}


def run(model, compiled, seed, device, log, save, p1_steps=3000, p2_steps=3000, batch=64, part=1):
    """part > 1 keeps one held-out item in that many (tests only)."""
    from tokenizers import Tokenizer
    text, probes = ROOT / "data/tinystories", ROOT / "data/K2/probes"
    tok = Tokenizer.from_file(str(text / "tokenizer.json"))
    own = questions(tok)[::part]
    pairs = [json.loads(x) for x in open(probes / "pairs.jsonl")][::part]
    natural = [json.loads(x) for x in open(probes / "natural.jsonl")][::part]
    valid = Windows(text / "valid.bin", np.load(text / "valid.starts.npy"), 512)
    marks = {s for s in T.EVALS2 if s < p2_steps} | {p2_steps}
    again = marks | {0, 10, 25, 50, 100}

    def at1(step):
        if step % 500 == 0 or step == p1_steps:
            model.eval()
            log({"phase": 1, "step": step, "questions": answer(model, own, tok, device)})
            model.train()

    def at2(step):
        model.eval()
        if step in again:
            log({"phase": 2, "step": step, "retention": answer(model, own, tok, device)})
        if step in marks or step in EARLY:
            log({"phase": 2, "step": step, "valid_loss": T.text_loss(model, valid, device, n=16 if part == 1 else 1, b=64 if part == 1 else 2),
                 "pairs": score_pairs(model, pairs, tok, device), "natural": score_natural(model, natural, device)})
        if step in marks:
            save(f"step-{step:05d}")
        model.train()
    data = Windows(DATA / "train.bin", np.load(DATA / "train.starts.npy"), 512)
    T.phase(model, compiled, data, TEXT, seed, 1, p1_steps, batch, device, log, at1)
    save("end-of-phase1")
    at2(0)
    T.phase(model, compiled, phase2(text), TEXT, seed, 2, p2_steps, batch, device, log, at2)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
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
    files = (PROTOCOL, Path(__file__), *(K2 / f"{m}.py" for m in ("train", "data", "model", "probes")))
    (out / "config.json").write_text(json.dumps({**vars(a), "arm": "ENGLISH", "lr": T.LR, "min_lr": T.MIN_LR, "warmup": T.WARMUP,
        "wd": T.WD, "data": json.loads((DATA / "manifest.json").read_text())["train"]["sha256"],
        "sha256": {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in files}}, indent=1))
    f, t0 = open(out / "log.jsonl", "a"), time.time()

    def log(row):
        row = {**row, "t": round(time.time() - t0, 1)}
        print(json.dumps(row), flush=True)
        f.write(json.dumps(row) + "\n")
        f.flush()
    run(model, torch.compile(model), a.seed, device, log,
        lambda name: torch.save({"model": model.state_dict(), "arm": "ENGLISH", "seed": a.seed}, out / f"{name}.pt"))
    (out / "done.json").write_text(json.dumps({"arm": "ENGLISH", "seed": a.seed, "seconds": time.time() - t0}))


if __name__ == "__main__":
    main()
