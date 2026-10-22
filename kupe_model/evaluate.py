#!/usr/bin/env python3
"""Evaluate a checkpoint: overall + per-language perplexity on held-out
Wikipedia text (corpus/*_heldout.txt, written by kupe_tokenizer.prepare_corpus).

    python -m kupe_model.evaluate --checkpoint checkpoints/pretrain/latest.pt \
        --tokenizer-dir kupe-tokenizer --corpus-dir corpus --device cpu

Every number this prints comes from an actual forward pass of the given
checkpoint over real held-out text — there is no synthetic fallback.
"""
from __future__ import annotations

import argparse
import glob
import json
import math
import os

import torch

from kupe_model.config import KupeSparkConfig
from kupe_model.data import PackedTextDataset, pretrain_collate
from kupe_model.env import autocast_dtype, device_auto, load_env, log
from kupe_model.modeling import KupeSparkForCausalLM
from kupe_tokenizer.hf_wrapper import KupeTokenizer
from kupe_tokenizer.languages import LANGUAGES


def load_model(checkpoint: str, tokenizer: KupeTokenizer, seq_len: int, device: str) -> KupeSparkForCausalLM:
    cfg = KupeSparkConfig(
        vocab_size=tokenizer.vocab_size,
        max_position_embeddings=seq_len,
        pad_token_id=tokenizer.pad_token_id,
        bos_token_id=tokenizer.bos_token_id,
        eos_token_id=tokenizer.eos_token_id,
    )
    model = KupeSparkForCausalLM(cfg).to(device)
    if checkpoint and os.path.exists(checkpoint):
        ckpt = torch.load(checkpoint, map_location=device)
        model.load_state_dict(ckpt["model"])
        log.info("loaded %s (step %d)", checkpoint, ckpt.get("step", -1))
    else:
        log.warning("no checkpoint found at %s -> evaluating a RANDOM-INIT model "
                   "(this is a code-correctness check, not a model quality result)", checkpoint)
    model.eval()
    return model


@torch.no_grad()
def eval_loss(model, dataset, device: str, dtype, batch_size: int = 8, max_batches: int = 200) -> float:
    if len(dataset) == 0:
        return float("nan")
    loader = torch.utils.data.DataLoader(dataset, batch_size=batch_size, shuffle=False,
                                         collate_fn=pretrain_collate)
    losses = []
    for i, batch in enumerate(loader):
        if i >= max_batches:
            break
        batch = {k: v.to(device) for k, v in batch.items()}
        with torch.autocast(device_type=device if device != "mps" else "cpu", dtype=dtype, enabled=dtype != torch.float32):
            out = model(**batch)
        losses.append(out.loss.item())
    return sum(losses) / max(len(losses), 1)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", default=None)
    ap.add_argument("--tokenizer-dir", default="kupe-tokenizer")
    ap.add_argument("--corpus-dir", default="corpus")
    ap.add_argument("--seq-len", type=int, default=256)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--out", default=None)
    ap.add_argument("--device", default=None)
    args = ap.parse_args()

    load_env()
    device = args.device or device_auto()
    dtype = autocast_dtype(device)

    tokenizer = KupeTokenizer.from_pretrained(args.tokenizer_dir)
    model = load_model(args.checkpoint, tokenizer, args.seq_len, device)

    results = {}
    heldout_files = sorted(glob.glob(os.path.join(args.corpus_dir, "*_heldout.txt")))
    for path in heldout_files:
        code = os.path.basename(path).replace("_heldout.txt", "")
        name = LANGUAGES.get(code, code)
        ds = PackedTextDataset(args.corpus_dir, tokenizer, args.seq_len, files=[path])
        loss = eval_loss(model, ds, device, dtype, batch_size=args.batch_size)
        ppl = math.exp(loss) if loss == loss else float("nan")
        results[code] = {"language": name, "blocks": len(ds), "loss": loss, "perplexity": ppl}
        log.info("%3s %-10s blocks=%4d loss=%.4f ppl=%.2f", code, name, len(ds), loss, ppl)

    overall_loss = sum(r["loss"] * r["blocks"] for r in results.values()) / max(
        sum(r["blocks"] for r in results.values()), 1)
    summary = {
        "checkpoint": args.checkpoint,
        "overall_loss": overall_loss,
        "overall_perplexity": math.exp(overall_loss) if overall_loss == overall_loss else float("nan"),
        "per_language": results,
    }
    log.info("overall: loss=%.4f ppl=%.2f", summary["overall_loss"], summary["overall_perplexity"])

    if args.out:
        os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
        with open(args.out, "w") as f:
            json.dump(summary, f, indent=2)
        log.info("wrote %s", args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
