"""Datasets for pretraining (packed token stream) and post-training
(ChatML conversations, loss on assistant turns only)."""
from __future__ import annotations

import glob
import json
import os
import random

import torch
from torch.utils.data import Dataset

from .chat import render_and_mask


class PackedTextDataset(Dataset):
    """Tokenizes every *.txt file under `corpus_dir` (one article per line —
    the format `kupe_tokenizer.prepare_corpus` writes), concatenates the
    token stream with EOS between articles, and slices it into fixed-length
    `seq_len` blocks. This is the standard "packing" scheme for pretraining:
    no padding, every position is real signal.

    Loads everything into memory as a single int32 tensor — fine at the
    corpus sizes here (tens to low hundreds of MB of text -> tens of
    millions of tokens); a real 400B-token run needs a sharded/streaming
    version of this same idea (see the README's note on scale)."""

    def __init__(self, corpus_dir: str, tokenizer, seq_len: int, files: list[str] | None = None):
        self.seq_len = seq_len
        self.tokenizer = tokenizer

        paths = files if files is not None else sorted(
            f for f in glob.glob(os.path.join(corpus_dir, "*.txt")) if not f.endswith("_heldout.txt")
        )
        ids: list[int] = []
        for path in paths:
            with open(path) as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    ids.extend(tokenizer.encode(line))
                    ids.append(tokenizer.eos_token_id)
        self.tokens = torch.tensor(ids, dtype=torch.int64)
        self.num_blocks = max(len(self.tokens) // seq_len - 1, 0)

    def __len__(self) -> int:
        return self.num_blocks

    def __getitem__(self, idx: int) -> dict:
        start = idx * self.seq_len
        chunk = self.tokens[start: start + self.seq_len + 1]
        input_ids = chunk[:-1]
        labels = chunk[1:].clone()
        return {"input_ids": input_ids, "labels": labels}


def pretrain_collate(batch: list[dict]) -> dict:
    input_ids = torch.stack([b["input_ids"] for b in batch])
    labels = torch.stack([b["labels"] for b in batch])
    return {"input_ids": input_ids, "labels": labels, "attention_mask": torch.ones_like(input_ids)}


class ChatDataset(Dataset):
    """Reads a JSONL file of {"turns": [{"role", "content"}, ...]} rows —
    see data/example_conversations.jsonl for the exact format expected —
    and renders + masks each with kupe_model.chat.render_and_mask."""

    def __init__(self, jsonl_path: str, tokenizer, max_len: int):
        self.tokenizer = tokenizer
        self.max_len = max_len
        self.rows: list[dict] = []
        with open(jsonl_path) as f:
            for line in f:
                line = line.strip()
                if line:
                    self.rows.append(json.loads(line))

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, idx: int) -> dict:
        turns = self.rows[idx]["turns"]
        input_ids, labels = render_and_mask(self.tokenizer, turns, self.max_len)
        return {"input_ids": input_ids, "labels": labels}


def sft_collate(batch: list[dict], pad_id: int) -> dict:
    max_len = max(len(b["input_ids"]) for b in batch)
    input_ids = torch.full((len(batch), max_len), pad_id, dtype=torch.int64)
    labels = torch.full((len(batch), max_len), -100, dtype=torch.int64)
    attention_mask = torch.zeros((len(batch), max_len), dtype=torch.int64)
    for i, b in enumerate(batch):
        n = len(b["input_ids"])
        input_ids[i, :n] = torch.tensor(b["input_ids"], dtype=torch.int64)
        labels[i, :n] = torch.tensor(b["labels"], dtype=torch.int64)
        attention_mask[i, :n] = 1
    return {"input_ids": input_ids, "labels": labels, "attention_mask": attention_mask}


def train_val_split(dataset: Dataset, val_frac: float, seed: int = 1337):
    from torch.utils.data import Subset
    n = len(dataset)
    idx = list(range(n))
    random.Random(seed).shuffle(idx)
    n_val = max(int(n * val_frac), 1) if n > 1 else 0
    val_idx, train_idx = idx[:n_val], idx[n_val:]
    return Subset(dataset, train_idx), Subset(dataset, val_idx)
