import pytest

from minigpt.tokenizer import BPETokenizer, merge_pair

TEXT = "the cat sat on the mat. the cat ate the rat.\n" * 20


@pytest.mark.parametrize("s", ["the cat", "", "  two  spaces\n\n\ttab ", "నమస్కారం ప్రపంచం", "price: ₹170/kg 🐔", "a_b __init__ x=1"])
def test_round_trip(s):
    tok = BPETokenizer.train(TEXT, 300)
    assert tok.decode(tok.encode(s)) == s


def test_merge_is_non_overlapping():
    assert merge_pair([1, 1, 1, 2], (1, 1), 9) == [9, 1, 2]


def test_common_words_compress():
    tok = BPETokenizer.train(TEXT, 300)
    assert len(tok.encode(" the")) == 1
    assert tok.vocab_size <= 300


def test_incremental_counts_match_naive_bpe():
    """The fast trainer must learn the same merges as the textbook algorithm."""
    from collections import Counter

    from minigpt.tokenizer import SPLIT

    text = TEXT + "banana bandana aaaa aaaaa mississippi missing misses " * 3
    words = [list(w.encode()) for w in SPLIT.findall(text)]
    naive = []
    for new_id in range(256, 276):
        c = Counter(p for w in words for p in zip(w, w[1:]))
        best = max(c, key=lambda p: (c[p], p))
        naive.append(best)
        words = [merge_pair(w, best, new_id) for w in words]
    assert BPETokenizer.train(text, 276).merges == naive


def test_save_load(tmp_path):
    tok = BPETokenizer.train(TEXT, 280)
    tok.save(tmp_path / "t.json")
    assert BPETokenizer.load(tmp_path / "t.json").encode(TEXT) == tok.encode(TEXT)


def test_vocab_too_small():
    with pytest.raises(ValueError):
        BPETokenizer.train(TEXT, 100)
