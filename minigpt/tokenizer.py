"""Byte-level Byte Pair Encoding (BPE), trained from scratch.

Text is first split into word-like pieces, so merges never cross a word
boundary. Every piece starts as raw UTF-8 bytes (ids 0-255), which means any
string in any language can be encoded and decoded without an <unk> token.
"""
from __future__ import annotations

import json
import re
from collections import Counter, defaultdict
from pathlib import Path

# A piece is an optional leading space plus letters, digits or punctuation;
# leftover whitespace (newlines, indentation) forms its own pieces.
SPLIT = re.compile(r" ?[^\W\d_]+| ?\d+| ?(?:[^\w\s]|_)+|\s+(?!\S)|\s+")

Pair = tuple[int, int]


def merge_pair(ids: list[int], pair: Pair, new_id: int) -> list[int]:
    """Replace every non-overlapping occurrence of `pair` with `new_id`."""
    out, i = [], 0
    while i < len(ids):
        if i + 1 < len(ids) and ids[i] == pair[0] and ids[i + 1] == pair[1]:
            out.append(new_id)
            i += 2
        else:
            out.append(ids[i])
            i += 1
    return out


class BPETokenizer:
    def __init__(self, merges: list[Pair] | None = None):
        self.merges: list[Pair] = [tuple(m) for m in (merges or [])]
        self._build()

    def _build(self) -> None:
        self.ranks = {pair: i for i, pair in enumerate(self.merges)}
        self.vocab = {i: bytes([i]) for i in range(256)}
        for i, (a, b) in enumerate(self.merges):
            self.vocab[256 + i] = self.vocab[a] + self.vocab[b]
        self._cache: dict[str, list[int]] = {}

    @property
    def vocab_size(self) -> int:
        return 256 + len(self.merges)

    @classmethod
    def train(cls, text: str, vocab_size: int) -> "BPETokenizer":
        """Learn merges by repeatedly joining the most frequent adjacent pair.

        Works on unique words with counts, and after each merge only touches
        the words that contained the merged pair. That keeps training fast.
        """
        if vocab_size < 256:
            raise ValueError("vocab_size must be at least 256 (one id per byte)")

        word_counts = Counter(SPLIT.findall(text))
        words = [list(w.encode("utf-8")) for w in word_counts]
        counts = list(word_counts.values())

        pair_counts: Counter[Pair] = Counter()
        where: dict[Pair, set[int]] = defaultdict(set)
        for i, ids in enumerate(words):
            for pair in zip(ids, ids[1:]):
                pair_counts[pair] += counts[i]
                where[pair].add(i)

        merges: list[Pair] = []
        while 256 + len(merges) < vocab_size and pair_counts:
            # Ties are broken by the pair itself so training is deterministic.
            best = max(pair_counts, key=lambda p: (pair_counts[p], p))
            if pair_counts[best] < 2:
                break
            new_id = 256 + len(merges)
            merges.append(best)

            for i in list(where[best]):
                old = words[i]
                for pair in zip(old, old[1:]):
                    pair_counts[pair] -= counts[i]
                    if pair_counts[pair] <= 0:
                        del pair_counts[pair]
                    where[pair].discard(i)
                new = merge_pair(old, best, new_id)
                words[i] = new
                for pair in zip(new, new[1:]):
                    pair_counts[pair] += counts[i]
                    where[pair].add(i)
        return cls(merges)

    def _encode_piece(self, piece: str) -> list[int]:
        if piece in self._cache:
            return self._cache[piece]
        ids = list(piece.encode("utf-8"))
        while len(ids) > 1:
            # Apply the earliest-learned merge first, exactly as in training.
            pair = min(zip(ids, ids[1:]), key=lambda p: self.ranks.get(p, float("inf")))
            if pair not in self.ranks:
                break
            ids = merge_pair(ids, pair, 256 + self.ranks[pair])
        self._cache[piece] = ids
        return ids

    def encode(self, text: str) -> list[int]:
        return [i for piece in SPLIT.findall(text) for i in self._encode_piece(piece)]

    def decode(self, ids: list[int]) -> str:
        return b"".join(self.vocab[i] for i in ids).decode("utf-8", errors="replace")

    def save(self, path: str | Path) -> None:
        Path(path).write_text(json.dumps({"merges": self.merges}), encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path) -> "BPETokenizer":
        return cls(json.loads(Path(path).read_text(encoding="utf-8"))["merges"])
