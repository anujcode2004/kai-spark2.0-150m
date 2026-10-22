"""KupeTokenizer: a thin, dependency-light wrapper around the trained
SentencePiece model, exposing the handful of methods the training/eval code
in kupe_model/ actually needs. No custom-class loading, no pinned
transformers version — just `sentencepiece`, which is what's really doing
the work underneath every HF "fast" tokenizer's slow-path fallback anyway.

    from kupe_tokenizer.hf_wrapper import KupeTokenizer
    tok = KupeTokenizer.from_pretrained("kupe-tokenizer")
    ids = tok.encode("Hello, how are you?")
    text = tok.decode(ids)
"""
from __future__ import annotations

import json
import os
from typing import Optional

import sentencepiece as spm


class KupeTokenizer:
    def __init__(self, sp: spm.SentencePieceProcessor, config: dict):
        self.sp = sp
        self.config = config
        self.pad_token_id = config["pad_token_id"]
        self.unk_token_id = config["unk_token_id"]
        self.bos_token_id = config["bos_token_id"]
        self.eos_token_id = config["eos_token_id"]
        self.im_start_id = config["im_start_id"]
        self.im_end_id = config["im_end_id"]

    @classmethod
    def from_pretrained(cls, path: str) -> "KupeTokenizer":
        model_file = os.path.join(path, "kupe_tokenizer.model")
        config_file = os.path.join(path, "tokenizer_config.json")
        sp = spm.SentencePieceProcessor(model_file=model_file)
        with open(config_file) as f:
            config = json.load(f)
        return cls(sp, config)

    @property
    def vocab_size(self) -> int:
        return self.sp.get_piece_size()

    def encode(self, text: str, add_bos: bool = False, add_eos: bool = False) -> list[int]:
        ids = self.sp.encode(text, out_type=int)
        if add_bos:
            ids = [self.bos_token_id] + ids
        if add_eos:
            ids = ids + [self.eos_token_id]
        return ids

    def decode(self, ids: list[int], skip_special_tokens: bool = True) -> str:
        if skip_special_tokens:
            specials = {self.pad_token_id, self.bos_token_id, self.eos_token_id}
            ids = [i for i in ids if i not in specials]
        return self.sp.decode(ids)

    def tokenize(self, text: str) -> list[str]:
        return self.sp.encode(text, out_type=str)

    def convert_tokens_to_ids(self, tokens: list[str]) -> list[int]:
        return [self.sp.piece_to_id(t) for t in tokens]

    def batch_encode(self, texts: list[str], **kwargs) -> list[list[int]]:
        return [self.encode(t, **kwargs) for t in texts]

    def fertility(self, text: str) -> float:
        """tokens produced / whitespace-delimited words — the standard
        cross-tokenizer comparison metric (lower = more efficient)."""
        n_words = max(len(text.split()), 1)
        n_tokens = len(self.encode(text))
        return n_tokens / n_words
