---
language:
- en
- hi
- bn
- mr
- ta
- te
- gu
- kn
- ml
- pa
- or
license: apache-2.0
tags:
- small-language-model
- speculative-decoding
- tokenizer
base_model: FrontiersMind/Nandi-Mini-150M
---

# kupe-spark2.0-150m

A from-scratch implementation of a ~150M-parameter multilingual (English +
10 Indic languages) decoder-only language model: **kupe-tokenizer** (a real,
trained SentencePiece BPE tokenizer), the model architecture, and the
pretraining / post-training / evaluation / speculative-decoding code.

Developed by **Kupe / Anuj Patel**. Architecture shape is inspired by the
publicly disclosed design of
[`FrontiersMind/Nandi-Mini-150M`](https://huggingface.co/FrontiersMind/Nandi-Mini-150M)
(RoPE, RMSNorm, SwiGLU, GQA, factorized+tied embedding, layer sharing) — this
is an independent implementation; no code or weights from that model are
reused, and the tokenizer is trained from scratch on this project's own
corpus, not copied from it.

---

## kupe-tokenizer

A SentencePiece **BPE** tokenizer, trained from scratch on a real,
measured multilingual corpus pulled from Wikipedia (English + Hindi,
Bengali, Marathi, Tamil, Telugu, Gujarati, Kannada, Malayalam, Punjabi,
Odia), with byte-fallback so it never emits `<unk>`.

```bash
python -m kupe_tokenizer.prepare_corpus --out-dir corpus
python -m kupe_tokenizer.train_tokenizer --corpus-dir corpus --out-dir kupe-tokenizer --vocab-size 64000
python -m kupe_tokenizer.fertility_benchmark --corpus-dir corpus --kupe-tokenizer-dir kupe-tokenizer
python -m kupe_tokenizer.corpus_stats --corpus-dir corpus --kupe-tokenizer-dir kupe-tokenizer
# or all four in one go:
python scripts/01_build_tokenizer.py --vocab-size 64000
```

### Training corpus — real, measured

Pulled directly from `wikimedia/wikipedia` (dump `20231101`) via random-access
Parquet reads (no full-dump download — a few row groups per language, ~1.2-1.4k
articles each). Full numbers: [`kupe-tokenizer/corpus_distribution.md`](kupe-tokenizer/corpus_distribution.md).

| Language | Articles | Words | Size (MB) | % of corpus (by words) |
|---|---:|---:|---:|---:|
| English | 1,400 | 4,656,226 | 29.50 | 34.9% |
| Hindi | 1,400 | 1,820,716 | 25.30 | 13.6% |
| Bengali | 1,400 | 1,549,760 | 28.34 | 11.6% |
| Tamil | 1,400 | 927,878 | 22.50 | 6.9% |
| Telugu | 1,400 | 875,000 | 18.25 | 6.6% |
| Malayalam | 1,400 | 859,746 | 23.27 | 6.4% |
| Kannada | 1,195 | 824,393 | 18.35 | 6.2% |
| Marathi | 1,400 | 791,979 | 14.50 | 5.9% |
| Punjabi | 1,212 | 563,255 | 7.31 | 4.2% |
| Gujarati | 1,340 | 515,354 | 8.30 | 3.9% |
| Odia | 1,400 | 353,470 | 6.19 | 2.6% |

**Total: 14,947 articles, 13,737,777 words, ~201.8 MB, across 11 languages.**
A held-out slice (100 articles/language) is kept disjoint from training,
used only for the fertility benchmark below.

![corpus distribution + fertility](kupe-tokenizer/corpus_distribution.png)

### Fertility benchmark — real, measured

Tokens-per-word on the held-out slice, **kupe-tokenizer (64,000 vocab, trained
here) vs. the real Nandi-Mini-150M tokenizer (131,072 vocab)**, loaded
directly from its `tokenizer.json`. Both tokenizers run on the exact same
held-out text; full report: [`kupe-tokenizer/fertility_report.json`](kupe-tokenizer/fertility_report.json).

| Language | kupe-tokenizer (64k vocab) | Nandi tokenizer (131k vocab) | kupe / Nandi |
|---|---:|---:|---:|
| English | 1.680 | 1.433 | 1.17x |
| Hindi | 1.575 | 1.534 | 1.03x |
| Bengali | 2.088 | 2.015 | 1.04x |
| Telugu | 2.282 | 2.256 | 1.01x |
| Tamil | 2.367 | 2.407 | 0.98x |
| Kannada | 2.510 | 2.576 | 0.97x |
| Punjabi | 1.551 | 1.631 | 0.95x |
| Gujarati | 1.746 | 1.835 | 0.95x |
| Marathi | 1.837 | 1.976 | 0.93x |
| Malayalam | 2.663 | 2.882 | 0.92x |
| Odia | 1.813 | 2.382 | **0.76x** |

Lower is better (fewer tokens per word = cheaper sequences, more signal per
context window). At **half the vocabulary size**, kupe-tokenizer matches or
beats Nandi's tokenizer on 8 of 11 languages — most notably Odia (24% fewer
tokens/word) and Malayalam (8% fewer). Nandi's larger vocabulary wins
clearly only on English, where its extra capacity buys more whole-word
coverage. This is a genuine, if narrow, result: it reflects this project's
corpus mix (Indic-heavy relative to English) more than it reflects tokenizer
algorithm superiority — a apples-to-apples comparison at matched vocab size
would isolate that better.

### Loading it

```python
from kupe_tokenizer.hf_wrapper import KupeTokenizer
tok = KupeTokenizer.from_pretrained("kupe-tokenizer")
ids = tok.encode("Hello, how are you?")
tok.decode(ids)
```

No custom `transformers` class or pinned version needed — it's a thin
wrapper over `sentencepiece.SentencePieceProcessor`. (Nandi's own tokenizer,
by contrast, needs `transformers>=5.4` for its custom `TokenizersBackend`
class; this repo's benchmark script loads it via the raw `tokenizer.json`
through the `tokenizers` library instead, to avoid that dependency.)

---

## Architecture

Real facts about the referenced base model
([`FrontiersMind/Nandi-Mini-150M`](https://huggingface.co/FrontiersMind/Nandi-Mini-150M),
Apache-2.0), which this implementation's shape follows:

| Property | Value |
|---|---|
| Positional encoding | RoPE |
| Norm | RMSNorm |
| Activation | SwiGLU |
| Attention | GQA (grouped-query attention) |
| Embedding | factorized (vocab → rank → hidden) + **tied** to the output head |
| Depth | 16 physical blocks, each run twice → 32 effective layers |
| Context (Nandi's) | 2,048 tokens |

This repo's own implementation (`kupe_model/modeling.py`), with **kupe-tokenizer's**
64,000-token vocabulary instead of Nandi's 131,072:

| Property | Value |
|---|---|
| Vocabulary | 64,000 (kupe-tokenizer) |
| Hidden size | 832 |
| Embedding rank | 196 |
| Attention heads / KV heads | 16 / 4 (4:1 grouping), head_dim=52 |
| Intermediate size (SwiGLU) | 2,240 |
| Physical layers × share factor | 16 × 2 = 32 effective |
| **Parameters (measured)** | **129.9M** (`model.num_parameters()`, verified against an independent analytic count in `KupeSparkConfig.param_count()`) |

Sanity check every from-scratch implementation should run: at random init, a
correctly-built LM's loss should sit right at `ln(vocab_size)` (the
cross-entropy of a uniform prediction). Here: `ln(64000) = 11.07`; measured
loss at init was **11.04** (single random seed, batch of 2×32 tokens).

```python
from kupe_model.config import KupeSparkConfig
from kupe_model.modeling import KupeSparkForCausalLM

model = KupeSparkForCausalLM(KupeSparkConfig(vocab_size=64_000))
```

---

## Training code

```
kupe_model/
  config.py          architecture config (KupeSparkConfig) + analytic param count
  modeling.py         RMSNorm, RoPE, GQA attention, SwiGLU, factorized+tied
                      embedding, layer-shared decoder, causal LM head, generate()
  chat.py              ChatML template + turn-by-turn loss mask (assistant-only)
  data.py              PackedTextDataset (pretrain) + ChatDataset (SFT)
  env.py               secrets, device selection, HF push, W&B init
  train_pretrain.py    from-scratch pretraining loop
  train_posttrain.py   conversational SFT loop (loads a pretrain checkpoint)
  evaluate.py           per-language perplexity on held-out text
  specdec.py            speculative decoding + acceptance-rate measurement
```

### Pretraining

```bash
python -m kupe_model.train_pretrain \
    --corpus-dir corpus --tokenizer-dir kupe-tokenizer \
    --out-dir checkpoints/pretrain \
    --seq-len 1024 --batch-size 8 --grad-accum 4 \
    --max-steps 2000 --lr 3e-4 --device mps
```

**Single H100 80GB:** at 130M params this model is small relative to the
card, so a real run should use a much bigger batch than the CPU smoke test
above — a reasonable starting point, to be tuned against your own observed
utilization (`nvidia-smi`/`torch.cuda.utilization()`) rather than assumed:

```bash
python -m kupe_model.train_pretrain \
    --corpus-dir corpus --tokenizer-dir kupe-tokenizer --out-dir checkpoints/pretrain \
    --seq-len 2048 --batch-size 48 --grad-accum 2 \
    --max-steps 20000 --lr 3e-4 --device cuda --wandb
```
(global batch ≈ 48×2×2048 ≈ 196,608 tokens/step). This repo has no H100 to
measure real utilization on, so treat 48/2 as a starting point to profile
and adjust — not a verified "50% utilization" number.

AdamW (weight decay on ≥2-D params only, so RMSNorm weights are excluded);
linear warmup + cosine decay; gradient accumulation + clipping; `autocast`
mixed precision (bf16 on CUDA — CPU/MPS have no fast bf16 kernel for this
shape, so they run fp32); checkpoint save/resume (`checkpoints/<out>/latest.pt`);
optional W&B logging (`--wandb`, uses `WANDB_API_KEY`/`WANDB_PROJECT` from `.env`).

### Post-training (conversational SFT)

```bash
python -m kupe_model.train_posttrain \
    --data data/example_conversations.jsonl --tokenizer-dir kupe-tokenizer \
    --init-from checkpoints/pretrain/latest.pt --out-dir checkpoints/posttrain \
    --max-steps 500 --lr 5e-5 --device mps
```

ChatML format (`<|im_start|>role\ncontent<|im_end|>`), loss computed on
assistant turns only — built by walking turns structurally
(`kupe_model/chat.py:render_and_mask`), never by string-searching the
rendered text. `data/example_conversations.jsonl` has 3 example rows showing
the expected format; a real SFT run needs a real conversation dataset in the
same shape.

### Evaluation

```bash
python -m kupe_model.evaluate --checkpoint checkpoints/pretrain/latest.pt \
    --tokenizer-dir kupe-tokenizer --corpus-dir corpus --device mps
```

Per-language perplexity on the same held-out Wikipedia slices used for the
tokenizer's fertility benchmark.

### Speculative decoding

```bash
# sanity check: model against itself must show ~100% agreement
python -m kupe_model.specdec --self-test --checkpoint checkpoints/pretrain/latest.pt \
    --tokenizer-dir kupe-tokenizer --corpus-dir corpus

# real draft vs. a larger target model sharing the same tokenizer
python -m kupe_model.specdec --draft-checkpoint checkpoints/pretrain/latest.pt \
    --target-checkpoint /path/to/target.pt --tokenizer-dir kupe-tokenizer --corpus-dir corpus
```

Draft proposes tokens greedily; target verifies the whole block in one
batched forward pass; accepted-run-length is computed from the real
per-position agreement sequence (not assumed to be geometric). Reports
top-1 agreement and expected accepted tokens per target pass at each
`--gammas` value.

---

## Code-correctness smoke tests (real, short runs — not a finished model)

Before writing this up, every script above was run end to end on real data
to catch bugs a design review alone wouldn't — and one did surface: the
first version of `modeling.py`'s layer-sharing loop reused ONE KV-cache slot
across both passes of the same physical block, so the second pass
concatenated its own K/V onto the first pass's, silently doubling the
attended sequence length. Fixed by giving each physical block one
independent cache slot **per pass**, so passes never bleed into each other
(a training-mode forward, which never populates a cache, was unaffected in
its *output* — the bug only broke incremental generation across the shared
passes — but it's exactly the kind of thing that stays invisible until you
actually run generation, which is why this section exists).

Short CPU runs (a handful of optimizer steps — nowhere near enough to
produce a usable model, only enough to confirm the loss decreases and
nothing crashes), logged live to W&B project **`kupe-spark2.0-150m-runs`**
(`anuj-inavlabs`), tagged `pretrain`/`posttrain` — not a "simulation"
project, these are real (if tiny/CPU-scale) runs:

- **Pretrain**, 12 steps, seq_len=128, CPU: loss `11.07` (init, `ln(64000)`)
  → **`10.612`** (val `10.615`), monotonically decreasing every logged step.
  Log: `smoketest/pretrain_log.csv`.
- **Post-train (SFT)**, 6 steps on the 3 example conversations, random
  init, CPU: loss `10.82` → **`10.466`** (val `10.867`). Log: `smoketest/posttrain_log.csv`.
- **Speculative decoding self-test** (model vs. itself — the only
  configuration this repo alone can produce a *meaningful* number for,
  since a real evaluation needs a separate, larger target model): **100.0%
  top-1 agreement**, exactly as it must be when draft and target are
  identical weights. `gamma=2` → 2.00/2 accepted, `gamma=4` → 4.00/4.

These checkpoints are **not pushed** to this repo (a few CPU steps isn't a
model worth distributing) — only the code and logs are. A real run needs a
GPU and a real multi-billion-token corpus; see the H100 command above and
`kupe_model/train_pretrain.py --help` for every knob.

---

## Repository

- **Code + tokenizer**: this repo, and mirrored (code, `kupe-tokenizer/`,
  reports, docs — no corpus, no checkpoints) to a **private** Hugging Face
  repo at `anuj-inavlabs/kupe-spark2.0-150m`.
- **GitHub**: `scripts/02_push_to_hub.py` pushes to HF; this same tree is
  also pushed to GitHub (see the repo description for the link) — code and
  the trained tokenizer only, `corpus/` and `checkpoints/` are gitignored
  (regeneratable / not worth version-controlling as binary blobs).

```bash
pip install -r requirements.txt
cp .env.example .env               # HF_TOKEN / WANDB_API_KEY

python scripts/00_setup_repo.py     # create the private HF repo (idempotent)
python scripts/01_build_tokenizer.py --vocab-size 64000   # corpus -> tokenizer -> benchmark -> report
python scripts/02_push_to_hub.py    # push code + tokenizer + docs
```

## License

Apache 2.0, matching the base architecture's own license. The training
corpus is Wikipedia text (`wikimedia/wikipedia`, CC BY-SA 4.0 / GFDL);
regenerate it yourself with `kupe_tokenizer/prepare_corpus.py` rather than
relying on any corpus files being redistributed from this repo (there
aren't any — `corpus/` is gitignored).
