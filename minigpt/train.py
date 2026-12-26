"""Train the tokenizer and the model, then score on the held-out test split.

    python -m minigpt.train --config configs/cpu.json
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import time
from contextlib import nullcontext
from dataclasses import asdict
from pathlib import Path

import torch

from .baselines import bigram_loss, unigram_loss
from .data import get_batch, load_text, split_text
from .model import GPT, GPTConfig
from .tokenizer import BPETokenizer


def lr_at(step: int, max_lr: float, warmup: int, total: int, min_ratio: float = 0.1) -> float:
    """Linear warmup, then cosine decay to min_ratio * max_lr."""
    if step < warmup:
        return max_lr * (step + 1) / warmup
    t = min(1.0, (step - warmup) / max(1, total - warmup))
    return max_lr * (min_ratio + (1 - min_ratio) * 0.5 * (1 + math.cos(math.pi * t)))


@torch.no_grad()
def full_loss(model: GPT, tokens: torch.Tensor, batch_size: int = 32) -> float:
    """Average loss over the whole split, in consecutive windows (not sampled)."""
    was_training = model.training
    model.eval()
    T, device = model.cfg.block_size, next(model.parameters()).device
    n = (len(tokens) - 1) // T
    x = tokens[: n * T].view(n, T)
    y = tokens[1 : n * T + 1].view(n, T)
    total = 0.0
    for i in range(0, n, batch_size):
        xb, yb = x[i : i + batch_size].to(device), y[i : i + batch_size].to(device)
        total += model(xb, yb)[1].item() * len(xb)
    model.train(was_training)
    return total / n


def make_optimizer(model: GPT, lr: float, weight_decay: float) -> torch.optim.AdamW:
    """Decay matrices only; biases and LayerNorm weights are left alone."""
    decay = [p for p in model.parameters() if p.dim() >= 2]
    no_decay = [p for p in model.parameters() if p.dim() < 2]
    groups = [{"params": decay, "weight_decay": weight_decay}, {"params": no_decay, "weight_decay": 0.0}]
    return torch.optim.AdamW(groups, lr=lr, betas=(0.9, 0.95))


def train(cfg: dict, out: Path, data_path: str = "data/input.txt") -> dict:
    torch.manual_seed(cfg["seed"])
    device = "cuda" if torch.cuda.is_available() else "cpu"
    out.mkdir(parents=True, exist_ok=True)

    parts = split_text(load_text(data_path))
    t0 = time.time()
    tok = BPETokenizer.train(parts["train"], cfg["model"]["vocab_size"])  # train split only
    tok.save(out / "tokenizer.json")
    data = {k: torch.tensor(tok.encode(v)) for k, v in parts.items()}
    chars_per_token = {k: len(parts[k]) / len(data[k]) for k in parts}
    print(f"tokenizer: {tok.vocab_size} tokens in {time.time() - t0:.1f}s, "
          f"{chars_per_token['train']:.2f} characters per token")

    mcfg = GPTConfig(**{**cfg["model"], "vocab_size": tok.vocab_size})
    model = GPT(mcfg).to(device)
    print(f"model: {model.num_params():,} parameters on {device}")
    opt = make_optimizer(model, cfg["lr"], cfg["weight_decay"])
    amp = torch.autocast("cuda", dtype=torch.bfloat16) if device == "cuda" else nullcontext()

    best, log, t0 = float("inf"), [], time.time()
    for step in range(cfg["steps"] + 1):
        if step % cfg["eval_every"] == 0 or step == cfg["steps"]:
            val = full_loss(model, data["val"])
            xb, yb = get_batch(data["train"], mcfg.block_size, 128, device, torch.Generator().manual_seed(0))
            model.eval()
            with torch.no_grad():
                tr = model(xb, yb)[1].item()
            model.train()
            log.append({"step": step, "train_loss": round(tr, 4), "val_loss": round(val, 4),
                        "seconds": round(time.time() - t0, 1)})
            print(log[-1], flush=True)
            if val < best:
                best = val
                torch.save({"model": model.state_dict(), "config": asdict(mcfg), "step": step}, out / "best.pt")
        if step == cfg["steps"]:
            break
        for g in opt.param_groups:
            g["lr"] = lr_at(step, cfg["lr"], cfg["warmup"], cfg["steps"])
        x, y = get_batch(data["train"], mcfg.block_size, cfg["batch_size"], device)
        with amp:
            loss = model(x, y)[1]
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
    train_seconds = time.time() - t0

    # The test split is touched once, with the checkpoint chosen on validation.
    ckpt = torch.load(out / "best.pt", map_location=device, weights_only=True)
    model.load_state_dict(ckpt["model"])
    test = full_loss(model, data["test"])
    losses = {
        "uniform guess": math.log(tok.vocab_size),
        "unigram": unigram_loss(data["train"], data["test"], tok.vocab_size),
        "bigram": bigram_loss(data["train"], data["val"], data["test"], tok.vocab_size),
        "mini-gpt": test,
    }
    cpt = chars_per_token["test"]
    metrics = {
        "device": device, "params": model.num_params(), "vocab_size": tok.vocab_size,
        "chars_per_token": round(cpt, 3), "best_step": ckpt["step"], "val_loss": round(best, 4),
        "train_seconds": round(train_seconds),
        "test": {k: {"loss": round(v, 4), "perplexity": round(math.exp(v), 1),
                     "bits_per_char": round(v / math.log(2) / cpt, 3)} for k, v in losses.items()},
    }
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2))
    with open(out / "log.csv", "w", newline="") as f:
        w = csv.DictWriter(f, log[0].keys())
        w.writeheader()
        w.writerows(log)
    print(json.dumps(metrics, indent=2))
    return metrics


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", default="configs/cpu.json")
    p.add_argument("--out", default="runs/cpu")
    p.add_argument("--data", default="data/input.txt", help="any UTF-8 text file")
    a = p.parse_args()
    train(json.loads(Path(a.config).read_text()), Path(a.out), a.data)


if __name__ == "__main__":
    main()
