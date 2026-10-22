"""Fertility benchmark: tokens-per-word for kupe-tokenizer vs. the real
FrontiersMind/Nandi-Mini-150M tokenizer (the tokenizer originally pulled
down for the kupe-spark-150m project), evaluated on a HELD-OUT slice of
Wikipedia the tokenizer was never trained on. Every number here comes from
actually running both tokenizers on the same real text — nothing here is
estimated or simulated.

Nandi's own tokenizer is loaded from its raw tokenizer.json via the
`tokenizers` library directly (NOT `transformers.AutoTokenizer`, which
needs the specific transformers>=5.4 build its custom Python class
requires) — this repo doesn't pin that dependency just for a benchmark.

    python -m kupe_tokenizer.fertility_benchmark --corpus-dir corpus \
        --kupe-tokenizer-dir kupe-tokenizer
"""
from __future__ import annotations

import argparse
import glob
import json
import os

import sentencepiece as spm
from huggingface_hub import hf_hub_download
from tokenizers import Tokenizer

from .languages import LANGUAGES


def load_nandi_tokenizer() -> Tokenizer:
    path = hf_hub_download("FrontiersMind/Nandi-Mini-150M", "tokenizer.json")
    return Tokenizer.from_file(path)


def load_kupe_tokenizer(path: str) -> spm.SentencePieceProcessor:
    return spm.SentencePieceProcessor(model_file=os.path.join(path, "kupe_tokenizer.model"))


def fertility(text: str, encode_fn) -> tuple[float, int, int]:
    n_words = max(len(text.split()), 1)
    n_tokens = len(encode_fn(text))
    return n_tokens / n_words, n_tokens, n_words


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--corpus-dir", default="corpus")
    ap.add_argument("--kupe-tokenizer-dir", default="kupe-tokenizer")
    ap.add_argument("--out", default="kupe-tokenizer/fertility_report.json")
    args = ap.parse_args()

    nandi = load_nandi_tokenizer()
    kupe = load_kupe_tokenizer(args.kupe_tokenizer_dir)

    results = {}
    for code, name in LANGUAGES.items():
        heldout_path = os.path.join(args.corpus_dir, f"{code}_heldout.txt")
        if not os.path.exists(heldout_path):
            continue
        with open(heldout_path) as f:
            text = f.read()

        kupe_fert, kupe_tok, n_words = fertility(text, lambda t: kupe.encode(t, out_type=int))
        nandi_fert, nandi_tok, _ = fertility(text, lambda t: nandi.encode(t).ids)

        results[code] = {
            "language": name,
            "heldout_words": n_words,
            "kupe_tokenizer": {"tokens": kupe_tok, "fertility": round(kupe_fert, 4)},
            "nandi_tokenizer": {"tokens": nandi_tok, "fertility": round(nandi_fert, 4)},
            "kupe_vs_nandi_ratio": round(kupe_fert / nandi_fert, 4),
        }
        print(f"{code:>3} {name:<10} words={n_words:6d}  "
             f"kupe-tokenizer={kupe_fert:.3f} tok/word ({kupe.vocab_size()} vocab)  "
             f"nandi={nandi_fert:.3f} tok/word ({nandi.get_vocab_size()} vocab)  "
             f"ratio={kupe_fert/nandi_fert:.2f}x")

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    report = {
        "method": "tokens / whitespace-delimited words, on a held-out Wikipedia slice "
                 "disjoint from the kupe-tokenizer training corpus",
        "kupe_tokenizer_vocab_size": kupe.vocab_size(),
        "nandi_tokenizer_vocab_size": nandi.get_vocab_size(),
        "results": results,
    }
    with open(args.out, "w") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)
    print(f"\nwrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
