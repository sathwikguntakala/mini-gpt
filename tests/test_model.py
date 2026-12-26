import math

import pytest
import torch

from minigpt.model import GPT, GPTConfig
from minigpt.train import full_loss, lr_at, make_optimizer

CFG = GPTConfig(vocab_size=64, block_size=16, n_layer=2, n_head=4, n_embd=32, dropout=0.0)


@pytest.fixture
def model():
    torch.manual_seed(0)
    return GPT(CFG).eval()


def test_initial_loss_is_near_uniform(model):
    x = torch.randint(64, (8, 16))
    _, loss, _ = model(x, torch.randint(64, (8, 16)))
    assert abs(loss.item() - math.log(64)) < 0.3


def test_no_peeking_at_future_tokens(model):
    a = torch.randint(64, (1, 16))
    b = a.clone()
    b[0, 10:] = (b[0, 10:] + 1) % 64
    la, lb = model(a)[0], model(b)[0]
    assert torch.allclose(la[:, :10], lb[:, :10], atol=1e-6)
    assert not torch.allclose(la[:, 10:], lb[:, 10:])


def test_kv_cache_gives_same_logits(model):
    x = torch.randint(64, (2, 12))
    full = model(x)[0]
    caches, steps = None, []
    for t in range(12):
        logits, _, caches = model(x[:, t : t + 1], caches=caches)
        steps.append(logits)
    assert torch.allclose(torch.cat(steps, 1), full, atol=1e-5)


def test_cached_greedy_generation_matches_uncached(model):
    x = torch.randint(64, (1, 4))
    n = CFG.block_size - 4
    assert torch.equal(model.generate(x, n, 0, use_cache=True), model.generate(x, n, 0, use_cache=False))


def test_generation_past_context_window(model):
    assert model.generate(torch.randint(64, (1, 4)), 50).shape == (1, 54)


def test_too_long_sequence_is_rejected(model):
    with pytest.raises(ValueError):
        model(torch.zeros(1, 17, dtype=torch.long))


def test_can_overfit_one_batch():
    torch.manual_seed(0)
    m = GPT(CFG).train()
    x, y = torch.randint(64, (4, 16)), torch.randint(64, (4, 16))
    opt = make_optimizer(m, 3e-3, 0.0)
    for _ in range(250):
        loss = m(x, y)[1]
        opt.zero_grad()
        loss.backward()
        opt.step()
    assert loss.item() < 0.1


def test_lr_schedule():
    assert lr_at(0, 1.0, 10, 100) == pytest.approx(0.1)
    assert lr_at(10, 1.0, 10, 100) == pytest.approx(1.0)
    assert lr_at(100, 1.0, 10, 100) == pytest.approx(0.1)


def test_full_loss_matches_manual(model):
    toks = torch.randint(64, (16 * 5 + 1,))
    x, y = toks[:-1].view(5, 16), toks[1:].view(5, 16)
    assert full_loss(model, toks, batch_size=2) == pytest.approx(model(x, y)[1].item(), abs=1e-5)


def test_matches_huggingface_gpt2(model):
    """Copy our weights into Hugging Face's GPT-2 and compare the logits."""
    tf = pytest.importorskip("transformers")
    hf = tf.GPT2LMHeadModel(tf.GPT2Config(
        vocab_size=64, n_positions=16, n_embd=32, n_layer=2, n_head=4,
        resid_pdrop=0, embd_pdrop=0, attn_pdrop=0)).eval()
    sd = {"transformer.wte.weight": model.tok_emb.weight, "transformer.wpe.weight": model.pos_emb.weight,
          "transformer.ln_f.weight": model.ln_f.weight, "transformer.ln_f.bias": model.ln_f.bias,
          "lm_head.weight": model.head.weight}
    for i, b in enumerate(model.blocks):
        h = f"transformer.h.{i}."
        for theirs, ours in {"ln_1": b.ln1, "ln_2": b.ln2}.items():
            sd[h + theirs + ".weight"], sd[h + theirs + ".bias"] = ours.weight, ours.bias
        for theirs, ours in {"attn.c_attn": b.attn.qkv, "attn.c_proj": b.attn.proj,
                             "mlp.c_fc": b.mlp.fc, "mlp.c_proj": b.mlp.proj}.items():
            # GPT-2 stores linear layers as Conv1D, i.e. transposed.
            sd[h + theirs + ".weight"], sd[h + theirs + ".bias"] = ours.weight.T, ours.bias
    missing, unexpected = hf.load_state_dict({k: v.detach().clone().contiguous() for k, v in sd.items()}, strict=False)
    assert not unexpected and not [m for m in missing if not m.endswith(("attn.bias", "masked_bias"))]
    x = torch.randint(64, (3, 16))
    with torch.no_grad():
        assert torch.allclose(model(x)[0], hf(x).logits, atol=1e-5)
