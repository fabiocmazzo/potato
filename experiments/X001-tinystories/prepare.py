"""Download TinyStoriesV2 (GPT-4 part), train a 4096-token byte-level BPE and tokenize.

uv run --group x001 python experiments/X001-tinystories/prepare.py data/tinystories

Writes {train,valid}.bin (uint16 tokens, stories separated by <|endoftext|>), {train,valid}.starts.npy
(the offset of every story) and tokenizer.json.
"""
import hashlib
import sys
import urllib.request
from pathlib import Path

import numpy as np
from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers

BASE = "https://huggingface.co/datasets/roneneldan/TinyStories/resolve/main/"
FILES = {"train": "TinyStoriesV2-GPT4-train.txt", "valid": "TinyStoriesV2-GPT4-valid.txt"}
EOT = "<|endoftext|>"
VOCAB = 4096
TOKENIZER_TEXT = 300_000_000          # characters of the training text used to fit the BPE


def stories(path):
    text = path.read_text(encoding="utf-8")
    return [s.strip() for s in text.split(EOT) if s.strip()]


def main(out):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    for split, name in FILES.items():
        target = out / name
        if not target.exists():
            print("downloading", name, flush=True)
            urllib.request.urlretrieve(BASE + name, target.with_suffix(".part"))
            target.with_suffix(".part").rename(target)
        print(split, hashlib.sha256(target.read_bytes()).hexdigest(), flush=True)

    train = stories(out / FILES["train"])
    print("train stories", len(train), flush=True)
    if (out / "tokenizer.json").exists():         # reuse it, so that every machine encodes the same way
        tok = Tokenizer.from_file(str(out / "tokenizer.json"))
    else:
        tok = fit(train, out)
    eot = tok.token_to_id(EOT)
    assert eot == 0
    encode(tok, eot, out, train)


def fit(train, out):
    tok = Tokenizer(models.BPE())
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tok.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(vocab_size=VOCAB, special_tokens=[EOT],
                                  initial_alphabet=pre_tokenizers.ByteLevel.alphabet())
    def sample():
        used = 0
        for s in train:
            if used > TOKENIZER_TEXT:
                return
            used += len(s)
            yield s
    tok.train_from_iterator(sample(), trainer)
    tok.save(str(out / "tokenizer.json"))
    return tok


def encode(tok, eot, out, train):
    for split, data in (("train", train), ("valid", stories(out / FILES["valid"]))):
        ids, starts, n = [], [], 0
        for i in range(0, len(data), 100_000):
            for enc in tok.encode_batch(data[i:i + 100_000]):
                starts.append(n)
                ids.append(np.asarray(enc.ids + [eot], dtype=np.uint16))
                n += len(enc.ids) + 1
            print(split, i + len(data[i:i + 100_000]), "stories", n, "tokens", flush=True)
        np.concatenate(ids).tofile(out / f"{split}.bin")
        np.save(out / f"{split}.starts.npy", np.asarray(starts, dtype=np.int64))


if __name__ == "__main__":
    main(sys.argv[1])
