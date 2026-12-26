"""Corpus download, train/val/test split and random batches."""
from __future__ import annotations

import urllib.request
from pathlib import Path

import torch

URL = "https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt"


def load_text(path: str | Path = "data/input.txt") -> str:
    """Read the corpus, downloading Tiny Shakespeare if the file is missing."""
    path = Path(path)
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        print(f"downloading corpus to {path}")
        urllib.request.urlretrieve(URL, path)
    return path.read_text(encoding="utf-8")


def split_text(text: str) -> dict[str, str]:
    """90/5/5 split in document order, so test text is never seen in training."""
    a, b = int(len(text) * 0.90), int(len(text) * 0.95)
    return {"train": text[:a], "val": text[a:b], "test": text[b:]}


def get_batch(tokens: torch.Tensor, block_size: int, batch_size: int, device="cpu", generator=None):
    ix = torch.randint(len(tokens) - block_size, (batch_size,), generator=generator).tolist()
    x = torch.stack([tokens[i : i + block_size] for i in ix])
    y = torch.stack([tokens[i + 1 : i + 1 + block_size] for i in ix])
    return x.to(device), y.to(device)
