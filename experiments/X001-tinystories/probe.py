"""Measures 3 to 7 of plan.md on one checkpoint.

uv run --group x001 python experiments/X001-tinystories/probe.py --data data/tinystories \
    --ckpt runs/x001-s100/step-010000.pt --out results/X001/step-010000
"""
import argparse
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from tokenizers import Tokenizer

sys.path.insert(0, str(Path(__file__).parent))
from arches import build, extras, modes  # noqa: E402

PRONOUNS = {"he", "she", "him", "her", "his", "hers", "they", "them", "their", "it", "its"}
CLASSES = ("name_first", "name_later", "pronoun", "other")
CONTEXT = 512


def words(tok, ids):
    """Word index of every token and the words, from byte-level pieces ('Ġ' starts a word)."""
    pieces = [tok.id_to_token(i) for i in ids]
    which, text, n = [], [], -1
    for i, p in enumerate(pieces):
        starts = p.startswith("Ġ") or p.startswith("Ċ") or i == 0 or not p[:1].isalnum() \
            or not pieces[i - 1][-1:].isalnum()
        if starts:
            n += 1
            text.append("")
        text[n] += tok.decode([ids[i]])
        which.append(n)
    return which, [w.strip() for w in text]


def classify(tok, ids):
    """Class of every token, and the name each name token belongs to (None otherwise)."""
    which, text = words(tok, ids)
    end = {".", "!", "?", "\"", "", "\n"}
    names = set()
    for k, w in enumerate(text):
        prev = text[k - 1][-1:] if k else ""
        if w.isalpha() and w[0].isupper() and w != "I" and prev not in end and k > 0:
            names.add(w)
    seen, cls, name = set(), [], []
    word_class = []
    for k, w in enumerate(text):
        if w in names:
            word_class.append("name_later" if w in seen else "name_first")
            seen.add(w)
        elif w.lower() in PRONOUNS:
            word_class.append("pronoun")
        else:
            word_class.append("other")
    for i in range(len(ids)):
        cls.append(word_class[which[i]])
        name.append(text[which[i]] if text[which[i]] in names else None)
    return cls, name


def load(ckpt, device):
    ck = torch.load(ckpt, map_location=device, weights_only=False)
    model = build(ck["cfg"].get("arch", "b-lm"), context=ck["cfg"]["context"]).to(device)
    model.load_state_dict(ck["model"])
    return model.eval(), ck["step"]


def windows(data, n, seed):
    tokens = np.memmap(Path(data) / "valid.bin", dtype=np.uint16, mode="r")
    starts = np.load(Path(data) / "valid.starts.npy")
    starts = starts[starts + CONTEXT + 1 <= len(tokens)]
    s = np.random.default_rng(seed).choice(starts, n, replace=False)
    return np.stack([tokens[i:i + CONTEXT + 1] for i in s]).astype(np.int64)


def first_story(x):
    """Length of the first story in each window (up to the first <|endoftext|>)."""
    end = [(row[1:] == 0).argmax() + 1 if (row[1:] == 0).any() else len(row) for row in x]
    return np.minimum(end, CONTEXT)


@torch.no_grad()
def losses(model, tok, x, device, b=32):
    """Mean loss by token class and slot mode, over the first story of each window."""
    gen = torch.Generator(device=device).manual_seed(7)
    total = {m: defaultdict(float) for m in modes(model)}
    count = defaultdict(int)
    lengths = first_story(x)
    for i in range(0, len(x), b):
        xb = torch.from_numpy(x[i:i + b]).to(device)
        ent = model.memory.identities(len(xb), device, gen)
        each = {}
        for mode in total:
            with torch.autocast(device.type, torch.bfloat16):
                logits = model(xb[:, :-1], slots=mode, ent=ent)
            each[mode] = F.cross_entropy(logits.float().transpose(1, 2), xb[:, 1:], reduction="none").cpu().numpy()
        for r in range(len(xb)):
            n = lengths[i + r]
            cls, _ = classify(tok, x[i + r, :n + 1].tolist())
            for p in range(n):                       # token p + 1 is predicted at position p
                c = cls[p + 1]
                count[c] += 1
                for mode in total:
                    total[mode][c] += float(each[mode][r, p])
    out = {m: {c: total[m][c] / max(1, count[c]) for c in CLASSES} for m in total}
    for m in out:
        out[m]["all"] = sum(total[m].values()) / sum(count.values())
    out["count"] = dict(count)
    return out


@torch.no_grad()
def binding(model, tok, x, device, b=32):
    """Write and read attention against the names of the first story of each window."""
    gen = torch.Generator(device=device).manual_seed(8)
    chunk = model.chunk
    stable, baseline, reads_hit, reads_total, chance = [], [], 0, 0, 0.0
    rng = np.random.default_rng(10)
    examples = []
    lengths = first_story(x)
    for i in range(0, len(x), b):
        xb = torch.from_numpy(x[i:i + b]).to(device)
        with torch.autocast(device.type, torch.bfloat16):
            _, info = model(xb[:, :-1], keep_attention=True, generator=gen)
        # writes: B, C, H, N, L -> weight of each slot on each token, averaged over heads
        w = info["writes"].float().mean(2)                                      # B, C, N, L
        w = w.permute(0, 2, 1, 3).flatten(2).cpu().numpy()                     # B, N, T
        r = None                                                                # no content reads (X002-B)
        if info["reads"]:
            r = torch.stack(info["reads"]).float().mean((0, 3))                 # B, C, L, N
            r = r.flatten(1, 2).cpu().numpy()                                   # B, T, N
        for k in range(len(xb)):
            n = lengths[i + k]
            _, name = classify(tok, x[i + k, :n + 1].tolist())
            slots = defaultdict(list)                                           # name -> [(position, slot)]
            for p in range(n):
                if name[p]:
                    slots[name[p]].append((p, int(w[k, :, p].argmax())))
            for nm, marks in slots.items():
                if len(marks) >= 3:
                    top = Counter(s for _, s in marks).most_common(1)[0][1]
                    stable.append(top / len(marks))
                    # The same measure on as many random positions of the same story.
                    random = Counter(int(w[k, :, p].argmax()) for p in rng.choice(n, len(marks), replace=False))
                    baseline.append(random.most_common(1)[0][1] / len(marks))
                    if len(examples) < 20:
                        examples.append({"name": nm, "slots": [s for _, s in marks]})
                # Read: predicting a later mention at p + 1, from position p, of a name written in an earlier chunk.
                for p, _ in (marks if r is not None else []):
                    q = p - 1
                    earlier = [s for pp, s in marks if pp // chunk < q // chunk]
                    if q < 0 or not earlier:
                        continue
                    reads_total += 1
                    reads_hit += int(r[k, q].argmax()) in set(earlier)
                    chance += len(set(earlier)) / model.memory.slots
    return {"characters": len(stable), "stability_mean": float(np.mean(stable)) if stable else None,
            "stability_random_positions": float(np.mean(baseline)) if baseline else None,
            "stability_quantiles": np.quantile(stable, [0.1, 0.5, 0.9]).tolist() if stable else None,
            "read_hits": reads_hit, "read_total": reads_total,
            "read_hit_rate": reads_hit / max(1, reads_total),
            "read_chance": chance / max(1, reads_total),
            "examples": examples}


@torch.no_grad()
def transplant(model, tok, x, device, start_chunk=4, pairs=128):
    """Give story A the slots of story B from start_chunk on; log-prob of B's names against A's names."""
    gen = torch.Generator(device=device).manual_seed(9)
    lengths = first_story(x)
    first_token = lambda nm: tok.encode(" " + nm).ids[0]
    rows = []
    for k in range(min(pairs, len(x) // 2)):
        a, bb = x[2 * k], x[2 * k + 1]
        la, lb = lengths[2 * k], lengths[2 * k + 1]
        na = {n for n in classify(tok, a[:la + 1].tolist())[1] if n}
        nb = {n for n in classify(tok, bb[:lb + 1].tolist())[1] if n}
        na, nb = na - nb, nb - na
        if not na or not nb or la <= (start_chunk + 1) * model.chunk:
            continue
        ta, tb = sorted({first_token(n) for n in na}), sorted({first_token(n) for n in nb})
        if set(ta) & set(tb):
            continue
        xa = torch.from_numpy(a[None, :-1]).to(device)
        xb = torch.from_numpy(bb[None, :-1]).to(device)
        ent = model.memory.identities(1, device, gen)
        with torch.autocast(device.type, torch.bfloat16):
            _, info = model(xb, keep_attention=True, ent=ent)
            after_b = info["after"]
            plain = model(xa, ent=ent)
            moved = model(xa, ent=ent, edit=lambda c, h: after_b[:, c] if c >= start_chunk - 1 else h)
        span = slice(start_chunk * model.chunk, la)
        score = {}
        for label, logits in (("plain", plain), ("transplant", moved)):
            lp = F.log_softmax(logits.float()[0, span], -1)
            score[label] = (torch.logsumexp(lp[:, ta], -1).mean().item(), torch.logsumexp(lp[:, tb], -1).mean().item())
        rows.append({"a_names": sorted(na), "b_names": sorted(nb),
                     "plain_logp_a": score["plain"][0], "plain_logp_b": score["plain"][1],
                     "transplant_logp_a": score["transplant"][0], "transplant_logp_b": score["transplant"][1]})
    mean = lambda key: float(np.mean([r[key] for r in rows])) if rows else None
    return {"pairs": len(rows), "start_token": start_chunk * model.chunk,
            **{k: mean(k) for k in ("plain_logp_a", "plain_logp_b", "transplant_logp_a", "transplant_logp_b")},
            "examples": rows[:10]}


@torch.no_grad()
def generate(model, ids, n, device, slots, temperature, seed):
    gen = torch.Generator(device=device).manual_seed(seed)
    ent = model.memory.identities(1, device, gen)
    ids = list(ids)
    for _ in range(n):
        t = len(ids)
        pad = -t % model.chunk
        x = torch.tensor([ids + [0] * pad], device=device)
        with torch.autocast(device.type, torch.bfloat16):
            logits = model(x, slots=slots, ent=ent)[0, t - 1].float()
        if temperature == 0:
            nxt = int(logits.argmax())
        else:
            probs = F.softmax(logits / temperature, -1)
            top = torch.topk(probs, 40)
            nxt = int(top.indices[torch.multinomial(top.values / top.values.sum(), 1, generator=gen)])
        if nxt == 0 or len(ids) >= CONTEXT:
            break
        ids.append(nxt)
    return ids


def continuations(model, tok, x, device, prompts=20, prompt_len=96, n=160):
    out = []
    lengths = first_story(x)
    picked = [k for k in range(len(x)) if lengths[k] > prompt_len + 40][:prompts]
    for k in picked:
        prompt = x[k, :prompt_len].tolist()
        row = {"prompt": tok.decode(prompt), "original": tok.decode(x[k, prompt_len:lengths[k]].tolist())}
        for slots in ("on", "off"):
            for temperature in (0, 0.8):
                ids = generate(model, prompt, n, device, slots, temperature, seed=k)
                row[f"{slots}_t{temperature}"] = tok.decode(ids[prompt_len:])
        out.append(row)
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", required=True)
    p.add_argument("--ckpt", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--windows", type=int, default=1024)
    a = p.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, step = load(a.ckpt, device)
    tok = Tokenizer.from_file(str(Path(a.data) / "tokenizer.json"))
    x = windows(a.data, a.windows, seed=2026)
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    result = {"step": step, **extras(model), "windows": a.windows,
              "losses": losses(model, tok, x, device),
              "binding": binding(model, tok, x, device),
              "transplant": transplant(model, tok, x, device)}
    out.with_suffix(".json").write_text(json.dumps(result, indent=1))
    rows = continuations(model, tok, x, device)
    with open(out.with_suffix(".continuations.md"), "w") as f:
        f.write(f"# X001 continuations, step {step}\n\nGreedy (t0) and sampled (t0.8, top-40), slots on and off.\n")
        for i, r in enumerate(rows):
            f.write(f"\n## {i + 1}\n\n**Prompt.** {r['prompt']}\n\n**Original.** {r['original']}\n")
            for key in ("on_t0", "off_t0", "on_t0.8", "off_t0.8"):
                f.write(f"\n**{key}.** {r[key]}\n")
    print(json.dumps({k: v for k, v in result.items() if k != "binding"} | {
        "binding": {k: v for k, v in result["binding"].items() if k != "examples"}}, indent=1)[:4000])


if __name__ == "__main__":
    main()
