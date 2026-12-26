"""Generate text from a trained checkpoint.

    python -m minigpt.generate --run runs/cpu --prompt "ROMEO:"
"""
from __future__ import annotations

import argparse
from pathlib import Path

import torch

from .model import GPT, GPTConfig
from .tokenizer import BPETokenizer


def load(run: str | Path, device: str = "cpu") -> tuple[GPT, BPETokenizer]:
    ckpt = torch.load(Path(run) / "best.pt", map_location=device, weights_only=True)
    model = GPT(GPTConfig(**ckpt["config"])).to(device)
    model.load_state_dict(ckpt["model"])
    return model.eval(), BPETokenizer.load(Path(run) / "tokenizer.json")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run", default="runs/cpu")
    p.add_argument("--prompt", default="ROMEO:\n")
    p.add_argument("--tokens", type=int, default=200)
    p.add_argument("--temperature", type=float, default=0.8)
    p.add_argument("--top-k", type=int, default=50)
    p.add_argument("--seed", type=int, default=0)
    a = p.parse_args()
    if not a.prompt:
        p.error("--prompt must not be empty")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model, tok = load(a.run, device)
    idx = torch.tensor([tok.encode(a.prompt)], device=device)
    gen = torch.Generator(device).manual_seed(a.seed)
    out = model.generate(idx, a.tokens, a.temperature, a.top_k, generator=gen)
    print(tok.decode(out[0].tolist()))


if __name__ == "__main__":
    main()
