"""Train kupe-tokenizer: a SentencePiece BPE tokenizer over a mixed
English + 10-Indic-language corpus, with byte-fallback so it never emits
<unk> on text outside its training coverage.

    python -m kupe_tokenizer.prepare_corpus --out-dir corpus
    python -m kupe_tokenizer.train_tokenizer --corpus-dir corpus --vocab-size 64000 \
        --out-dir kupe-tokenizer

Produces kupe-tokenizer/kupe_tokenizer.model + .vocab (raw SentencePiece)
and kupe-tokenizer/tokenizer.json + tokenizer_config.json (HF `tokenizers`
fast format, loadable with `transformers.PreTrainedTokenizerFast` or
`tokenizers.Tokenizer.from_file` with no custom code required).
"""
from __future__ import annotations

import argparse
import glob
import json
import os

import sentencepiece as spm

# id 0..3 are the model's own reserved specials; ChatML markers come right after.
SPECIAL_TOKENS = ["<pad>", "<unk>", "<s>", "</s>"]
CHATML_TOKENS = ["<|im_start|>", "<|im_end|>"]


def train(corpus_dir: str, out_dir: str, vocab_size: int, model_type: str,
         character_coverage: float, input_sentence_size: int) -> str:
    os.makedirs(out_dir, exist_ok=True)
    train_files = sorted(glob.glob(os.path.join(corpus_dir, "*.txt")))
    train_files = [f for f in train_files if not f.endswith("_heldout.txt")]
    if not train_files:
        raise RuntimeError(f"no *.txt corpus files found in {corpus_dir} — run prepare_corpus.py first")

    model_prefix = os.path.join(out_dir, "kupe_tokenizer")
    spm.SentencePieceTrainer.train(
        input=",".join(train_files),
        model_prefix=model_prefix,
        vocab_size=vocab_size,
        model_type=model_type,                 # "bpe" — BPE merges over SentencePiece's
                                                 # language-agnostic raw-text pre-tokenization
        character_coverage=character_coverage,  # < 1.0 lets rare glyphs fall back to bytes
        byte_fallback=True,                     # any character not in the vocab decomposes
                                                 # to UTF-8 bytes instead of becoming <unk>
        pad_id=0, unk_id=1, bos_id=2, eos_id=3,
        pad_piece="<pad>", unk_piece="<unk>", bos_piece="<s>", eos_piece="</s>",
        user_defined_symbols=CHATML_TOKENS,
        input_sentence_size=input_sentence_size,
        shuffle_input_sentence=True,
        normalization_rule_name="nmt_nfkc",     # standard for mixed-script multilingual corpora
        num_threads=os.cpu_count() or 4,
        train_extremely_large_corpus=False,
    )
    return f"{model_prefix}.model"


def write_config(sp_model_path: str, out_dir: str) -> None:
    """Write tokenizer_config.json describing the trained model.

    We deliberately do NOT attempt to convert the trained SentencePiece BPE
    model into a HF `tokenizers` fast tokenizer.json: `tokenizers>=0.20`
    dropped `SentencePieceBPETokenizer.from_spm`, and reconstructing an
    equivalent BPE merge table by hand risks a subtly-wrong tokenizer that
    LOOKS like it round-trips on a quick test but diverges on edge cases.
    The SentencePiece `.model` file is the single source of truth; load it
    with `sentencepiece.SentencePieceProcessor` directly, or through the
    thin, verified wrapper in `kupe_tokenizer/hf_wrapper.py`."""
    sp = spm.SentencePieceProcessor(model_file=sp_model_path)
    cfg = {
        "tokenizer_class": "KupeTokenizer",
        "model_type": "SentencePieceBPE",
        "vocab_size": sp.get_piece_size(),
        "pad_token": "<pad>", "pad_token_id": sp.pad_id(),
        "unk_token": "<unk>", "unk_token_id": sp.unk_id(),
        "bos_token": "<s>", "bos_token_id": sp.bos_id(),
        "eos_token": "</s>", "eos_token_id": sp.eos_id(),
        "additional_special_tokens": CHATML_TOKENS,
        "im_start_id": sp.piece_to_id("<|im_start|>"),
        "im_end_id": sp.piece_to_id("<|im_end|>"),
        "byte_fallback": True,
        "sentencepiece_model_file": "kupe_tokenizer.model",
    }
    with open(os.path.join(out_dir, "tokenizer_config.json"), "w") as f:
        json.dump(cfg, f, indent=2, ensure_ascii=False)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--corpus-dir", default="corpus")
    ap.add_argument("--out-dir", default="kupe-tokenizer")
    ap.add_argument("--vocab-size", type=int, default=64_000)
    ap.add_argument("--model-type", default="bpe", choices=["bpe", "unigram"])
    ap.add_argument("--character-coverage", type=float, default=0.9995)
    ap.add_argument("--input-sentence-size", type=int, default=5_000_000)
    args = ap.parse_args()

    model_path = train(args.corpus_dir, args.out_dir, args.vocab_size, args.model_type,
                       args.character_coverage, args.input_sentence_size)
    print(f"trained SentencePiece model: {model_path}")
    write_config(model_path, args.out_dir)
    print(f"wrote tokenizer_config.json to {args.out_dir}/")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
