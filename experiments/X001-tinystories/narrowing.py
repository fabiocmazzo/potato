"""Does reading the slots narrow the story? Measures (a)-(e) of the follow-up in results.md.

uv run --group x001 python experiments/X001-tinystories/narrowing.py --out results/X001/narrowing.json
"""
import argparse
import json
import re
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from tokenizers import Tokenizer

sys.path.insert(0, str(Path(__file__).parent))
from probe import load  # noqa: E402

NOUNS = ("ball kite balloon dog cat box tree car doll cake apple flower bird toy book hat boat bike bear duck "
         "fish frog truck train cookie rock shell stick cup bag").split()
PROMPT, NEW, FORCED = 64, 160, 128


def pairs(data, tok, n, seed):
    """Prompts of PROMPT tokens with a noun from NOUNS, their edited copies, and the real continuations."""
    tokens = np.memmap(Path(data) / "valid.bin", dtype=np.uint16, mode="r")
    starts = np.load(Path(data) / "valid.starts.npy")
    noun_id = {tok.encode(" " + w).ids[0]: w for w in NOUNS}
    rng = np.random.default_rng(seed)
    out = []
    for s in rng.permutation(starts):
        x = tokens[s:s + PROMPT + FORCED].astype(np.int64)
        if len(x) < PROMPT + FORCED or (x[1:] == 0).any():
            continue
        prompt = x[:PROMPT]
        present = [i for i in dict.fromkeys(prompt.tolist()) if i in noun_id]
        if not present:
            continue
        old = present[0]
        choices = [i for i in noun_id if i not in prompt.tolist()]
        new = int(rng.choice(choices))
        edited = np.where(prompt == old, new, prompt)
        out.append({"prompt": prompt, "edited": edited, "real": x[PROMPT:], "old": noun_id[old], "new": noun_id[new]})
        if len(out) == n:
            return out
    return out


@torch.no_grad()
def generate(model, prompts, ent, slots, temperature, seed, device):
    """Batched continuation of equal-length prompts. Returns (B, NEW) token ids."""
    gen = torch.Generator(device=device).manual_seed(seed)
    b = len(prompts)
    total = PROMPT + NEW
    x = torch.zeros(b, total + (-total % model.chunk), dtype=torch.long, device=device)
    x[:, :PROMPT] = torch.as_tensor(np.stack(prompts), device=device)
    for t in range(PROMPT, total):
        with torch.autocast(device.type, torch.bfloat16):
            logits = model(x, slots=slots, ent=ent)[:, t - 1].float()
        if temperature == 0:
            nxt = logits.argmax(-1)
        else:
            top = torch.topk(F.softmax(logits / temperature, -1), 40)
            pick = torch.multinomial(top.values / top.values.sum(-1, keepdim=True), 1, generator=gen)
            nxt = top.indices.gather(1, pick)[:, 0]
        x[:, t] = nxt
    return x[:, PROMPT:total].cpu().numpy()


@torch.no_grad()
def forced_js(model, a, b, real, ent, slots, device):
    """Mean Jensen-Shannon divergence between next-token distributions on the real continuation."""
    out = []
    for i in range(0, len(a), 50):
        xa = np.concatenate([np.stack(a[i:i + 50]), np.stack(real[i:i + 50])], 1)
        xb = np.concatenate([np.stack(b[i:i + 50]), np.stack(real[i:i + 50])], 1)
        pad = -xa.shape[1] % model.chunk
        xa = torch.as_tensor(np.pad(xa, ((0, 0), (0, pad))), device=device)
        xb = torch.as_tensor(np.pad(xb, ((0, 0), (0, pad))), device=device)
        with torch.autocast(device.type, torch.bfloat16):
            la = model(xa, slots=slots, ent=ent[i:i + 50]).float()[:, PROMPT - 1:PROMPT - 1 + FORCED].log_softmax(-1)
            lb = model(xb, slots=slots, ent=ent[i:i + 50]).float()[:, PROMPT - 1:PROMPT - 1 + FORCED].log_softmax(-1)
        m = torch.logaddexp(la, lb) - np.log(2)
        js = 0.5 * ((la.exp() * (la - m)).sum(-1) + (lb.exp() * (lb - m)).sum(-1))
        out.append(js.mean(1).cpu().numpy())
    return np.concatenate(out)


def divergence(a, b):
    diff = a != b
    return np.where(diff.any(1), diff.argmax(1), a.shape[1])


def words(tok, ids):
    stop = np.flatnonzero(ids == 0)
    ids = ids[:stop[0]] if len(stop) else ids
    return re.findall(r"[a-z']+", tok.decode(ids.tolist()).lower())


def mentions(tok, ids, noun):
    return noun in words(tok, ids)


def trigrams(w):
    return {tuple(w[i:i + 3]) for i in range(len(w) - 2)}


def jaccard_matrix(sets):
    n = len(sets)
    m = np.zeros((n, n))
    for i in range(n):
        for j in range(i + 1, n):
            u = len(sets[i] | sets[j])
            m[i, j] = m[j, i] = len(sets[i] & sets[j]) / u if u else 0
    return m


def loops(w):
    grams = [tuple(w[i:i + 4]) for i in range(len(w) - 3)]
    return any(grams.count(g) >= 3 for g in set(grams))


def bootstrap(on, off, rng, reps=5000):
    """Paired difference on - off of the means, with a 95% interval."""
    on, off = np.asarray(on, float), np.asarray(off, float)
    idx = rng.integers(0, len(on), (reps, len(on)))
    d = on[idx].mean(1) - off[idx].mean(1)
    return {"on": on.mean(), "off": off.mean(), "diff": on.mean() - off.mean(),
            "ci95": np.quantile(d, [0.025, 0.975]).tolist()}


def bootstrap_template(m_on, m_off, rng, reps=2000):
    n = len(m_on)
    mean = lambda m, idx: m[np.ix_(idx, idx)][idx[:, None] != idx[None, :]].mean()
    full = np.arange(n)
    d = []
    for _ in range(reps):
        idx = rng.integers(0, n, n)
        d.append(mean(m_on, idx) - mean(m_off, idx))
    return {"on": mean(m_on, full), "off": mean(m_off, full), "diff": mean(m_on, full) - mean(m_off, full),
            "ci95": np.quantile(d, [0.025, 0.975]).tolist()}


def main():
    global PROMPT
    p = argparse.ArgumentParser()
    p.add_argument("--data", default="data/tinystories")
    p.add_argument("--ckpt", default="runs/x001-s100/step-010000.pt")
    p.add_argument("--out", default="results/X001/narrowing.json")
    p.add_argument("--n", type=int, default=200)
    p.add_argument("--prompt", type=int, default=PROMPT, help="prompt length in tokens (registered: 64)")
    a = p.parse_args()
    PROMPT = a.prompt
    device = torch.device("cuda")
    model, step = load(a.ckpt, device)
    tok = Tokenizer.from_file(str(Path(a.data) / "tokenizer.json"))
    ps = pairs(a.data, tok, a.n, seed=31)
    n = len(ps)
    ent = model.memory.identities(n, device, torch.Generator(device=device).manual_seed(32))
    rng = np.random.default_rng(33)
    orig, edit, real = [q["prompt"] for q in ps], [q["edited"] for q in ps], [q["real"] for q in ps]

    gens, res = {}, {"step": step, "pairs": n}
    for slots in ("on", "off"):
        gens[slots] = {"orig": generate(model, orig, ent, slots, 0, 0, device),
                       "edit": generate(model, edit, ent, slots, 0, 0, device),
                       "orig_t0.8": generate(model, orig, ent, slots, 0.8, 34, device)}
    js = {s: forced_js(model, orig, edit, real, ent, s, device) for s in ("on", "off")}

    div = {s: divergence(gens[s]["orig"], gens[s]["edit"]) for s in gens}
    res["a_divergence"] = bootstrap(div["on"], div["off"], rng)
    res["a_divergence"]["median"] = {s: float(np.median(div[s])) for s in div}
    res["a_divergence"]["never_diverge"] = {s: float((div[s] == NEW).mean()) for s in div}
    res["b_forced_js"] = bootstrap(js["on"], js["off"], rng)
    kept = {s: [mentions(tok, gens[s]["edit"][i], ps[i]["new"]) for i in range(n)] for s in gens}
    kept_orig = {s: [mentions(tok, gens[s]["orig"][i], ps[i]["old"]) for i in range(n)] for s in gens}
    res["c_new_noun_kept"] = bootstrap(kept["on"], kept["off"], rng)
    res["c_old_noun_kept_reference"] = bootstrap(kept_orig["on"], kept_orig["off"], rng)
    for key, label in (("orig", "greedy"), ("orig_t0.8", "sampled")):
        sets = {s: [trigrams(words(tok, g)) for g in gens[s][key]] for s in gens}
        res[f"d_template_{label}"] = bootstrap_template(jaccard_matrix(sets["on"]), jaccard_matrix(sets["off"]), rng)
        lp = {s: [loops(words(tok, g)) for g in gens[s][key]] for s in gens}
        res[f"e_repetition_{label}"] = bootstrap(lp["on"], lp["off"], rng)
    res["examples"] = [{"old": ps[i]["old"], "new": ps[i]["new"], "prompt": tok.decode(orig[i].tolist()),
                        **{f"{s}_{k}": tok.decode(gens[s][k][i].tolist()) for s in gens for k in ("orig", "edit")},
                        "divergence": {s: int(div[s][i]) for s in div}} for i in range(8)]
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(res, indent=1, default=float))
    print(json.dumps({k: v for k, v in res.items() if k != "examples"}, indent=1, default=float))


if __name__ == "__main__":
    main()
