"""Continue a text with POTATO-B-LM (X001) or its attention-bias variants (X002, X002-B).

uv run --group x001 python experiments/X001-tinystories/complete.py "Once upon a time" --tokens 200 --model x002b
"""
import argparse
import sys
from pathlib import Path

import torch
from tokenizers import Tokenizer

sys.path.insert(0, str(Path(__file__).parent))
from arches import modes  # noqa: E402
from probe import CONTEXT, generate, load  # noqa: E402

MODELS = {"x001": "runs/x001-s100", "x002": "runs/x002-s100", "x002b": "runs/x002b-s100"}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("text")
    p.add_argument("--tokens", type=int, default=200)
    p.add_argument("--temperature", type=float, default=0.8, help="0 for greedy")
    p.add_argument("--slots", default="on", help="on, off, and for X002 also nobias or nocontent")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--model", choices=sorted(MODELS), default="x001")
    p.add_argument("--ckpt", help="a checkpoint file; overrides --model")
    p.add_argument("--data", default="data/tinystories")
    a = p.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, _ = load(a.ckpt or f"{MODELS[a.model]}/step-010000.pt", device)
    if a.slots not in modes(model) or a.slots == "other":
        sys.exit(f"--slots must be one of {[m for m in modes(model) if m != 'other']} for this model")
    tok = Tokenizer.from_file(str(Path(a.data) / "tokenizer.json"))
    prompt = tok.encode(a.text).ids[-(CONTEXT - 1):]
    ids = generate(model, prompt, min(a.tokens, CONTEXT - len(prompt)), device, a.slots, a.temperature, a.seed)
    print(a.text + tok.decode(ids[len(prompt):]))


if __name__ == "__main__":
    main()
