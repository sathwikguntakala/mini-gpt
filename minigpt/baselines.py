"""Unigram and bigram models. If the GPT can't beat these, it learned nothing."""
from __future__ import annotations

import torch


def unigram_loss(train: torch.Tensor, test: torch.Tensor, vocab_size: int) -> float:
    counts = torch.bincount(train, minlength=vocab_size).double() + 1
    return -(counts / counts.sum()).log()[test[1:]].mean().item()


def bigram_loss(train: torch.Tensor, val: torch.Tensor, test: torch.Tensor, vocab_size: int) -> float:
    """Bigram counts interpolated with unigrams; the mix is tuned on validation."""
    uni = torch.bincount(train, minlength=vocab_size).double() + 1
    uni /= uni.sum()
    pairs = torch.bincount(train[:-1] * vocab_size + train[1:], minlength=vocab_size**2)
    pairs = pairs.view(vocab_size, vocab_size).double()
    totals = pairs.sum(1, keepdim=True)
    bi = torch.where(totals > 0, pairs / totals.clamp(min=1), uni)

    def loss(data: torch.Tensor, lam: float) -> float:
        p = lam * bi[data[:-1], data[1:]] + (1 - lam) * uni[data[1:]]
        return -p.log().mean().item()

    best = min((l / 20 for l in range(1, 20)), key=lambda lam: loss(val, lam))
    return loss(test, best)
