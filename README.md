# Mini GPT

A GPT-style language model built from scratch in PyTorch: the tokenizer, attention, training loop and text generation are all written by hand.

![Training loss falls steadily, and mini GPT beats the three baselines on held-out text](results/training.png)

## Results

A model with 2.0 million parameters, trained for 3,000 steps on a 2-core CPU using Tiny Shakespeare. The last 5% of the text was held out and scored once.

| Model | Test loss | Perplexity | Bits per character |
|---|---|---|---|
| Uniform guess | 6.93 | 1024.0 | 4.49 |
| Unigram counts | 5.70 | 297.7 | 3.69 |
| Bigram counts | 4.12 | 61.5 | 2.67 |
| **Mini GPT** | **3.59** | **36.2** | **2.33** |

Generating 124 tokens runs at 886 tokens per second with the key-value cache and 261 without it, a 3.4x speedup on the same CPU.

A sample, prompted with `ROMEO:`

```text
ROMEO:
A man, you, sir; it is true, nor all,
A matterny in the guilty, I
And therefore give thee straw my bed.

PETRUCHIO:
Such guardant is the sun of my body:
```

It has learned the layout of a play, character names and many real words. It has not learned to make sense, which is expected at this size.

## What is built by hand

| Part | File | Notes |
|---|---|---|
| Byte-level BPE tokenizer | `minigpt/tokenizer.py` | Handles any language, including Telugu. Counts are updated incrementally, so learning 768 merges takes about a second |
| Causal self-attention | `minigpt/model.py` | Scores, mask, softmax and weighted sum written out, with multiple heads |
| Transformer blocks | `minigpt/model.py` | Pre-norm, residual connections, tied embeddings, scaled initialisation |
| Key-value cache | `minigpt/model.py` | Generation reuses earlier attention keys and values |
| Training loop | `minigpt/train.py` | Warmup and cosine schedule, gradient clipping, best checkpoint kept by validation loss |
| Baselines | `minigpt/baselines.py` | Unigram and bigram models trained on the same tokens |

## How I know it is correct

`pytest` runs 21 tests. The most useful ones:

- **Same logits as GPT-2.** The model's weights are copied into Hugging Face's GPT-2 and both give the same output.
- **No looking ahead.** Changing later tokens never changes earlier predictions.
- **The cache changes nothing but speed.** Cached and uncached generation give identical text.
- **The fast tokenizer trainer matches the simple version** of the algorithm, merge for merge.
- **The model can memorise one batch**, which shows that gradients reach every part.

## Run it

```bash
pip install -r requirements.txt

python -m minigpt.train --config configs/cpu.json --out runs/cpu
python -m minigpt.generate --run runs/cpu --prompt "ROMEO:"
```

The text is downloaded on the first run. To train on your own text, add `--data my_text.txt`.

With an NVIDIA GPU, `configs/gpu.json` trains a larger model with twice the context length. I have not published results for it yet.

```bash
python -m minigpt.train --config configs/gpu.json --out runs/gpu
```

Tests and plots:

```bash
pip install -r requirements-dev.txt
pytest
python scripts/plot.py runs/cpu
```

## What I would try next

- Train longer: validation loss was still falling slowly at the last step.
- Replace learned positions with rotary embeddings and compare them on the same test text.

## Author

Made by **Sathwik Guntakala**. [GitHub](https://github.com/sathwikguntakala) · [LinkedIn](https://www.linkedin.com/in/sathwik-guntakala-226213411) · [Portfolio](https://sathwik-guntakala.netlify.app/)

## Credits

Tiny Shakespeare comes from Andrej Karpathy's [char-rnn](https://github.com/karpathy/char-rnn). The architecture follows GPT-2 (Radford et al., 2019).

MIT License.
