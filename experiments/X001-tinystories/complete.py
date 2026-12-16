"""Continue a text with POTATO-B-LM.

uv run --group x001 python experiments/X001-tinystories/complete.py "Once upon a time" --tokens 200
"""
import argparse
import sys
from pathlib import Path

import torch
from tokenizers import Tokenizer

sys.path.insert(0, str(Path(__file__).parent))
from probe import CONTEXT, generate, load  # noqa: E402


def main():
    p = argparse.ArgumentParser()
    p.add_argument("text")
    p.add_argument("--tokens", type=int, default=200)
    p.add_argument("--temperature", type=float, default=0.8, help="0 for greedy")
    p.add_argument("--slots", choices=("on", "off"), default="on")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--ckpt", default="runs/x001-s100/step-010000.pt")
    p.add_argument("--data", default="data/tinystories")
    a = p.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, _ = load(a.ckpt, device)
    tok = Tokenizer.from_file(str(Path(a.data) / "tokenizer.json"))
    prompt = tok.encode(a.text).ids[-(CONTEXT - 1):]
    ids = generate(model, prompt, min(a.tokens, CONTEXT - len(prompt)), device, a.slots, a.temperature, a.seed)
    print(a.text + tok.decode(ids[len(prompt):]))


if __name__ == "__main__":
    main()
