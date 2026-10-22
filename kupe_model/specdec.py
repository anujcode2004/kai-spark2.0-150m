#!/usr/bin/env python3
"""Speculative decoding: a draft model proposes `gamma` tokens greedily, the
target model verifies all of them in ONE batched forward pass (teacher-
forced over the drafted continuation), and we accept the longest prefix
where the target's own greedy choice agrees with the draft's. Every
accepted token is one token the target didn't have to run its own
autoregressive step to produce.

Measures, over real data, on real model(s):
  - top-1 agreement: P(draft's argmax == target's argmax) at each position
  - expected accepted tokens per target forward pass, at each gamma in --gammas

    # sanity check: a model against itself must show ~100% agreement
    python -m kupe_model.specdec --self-test --checkpoint checkpoints/pretrain/latest.pt \
        --tokenizer-dir kupe-tokenizer --corpus-dir corpus

    # real draft vs. target
    python -m kupe_model.specdec --draft-checkpoint checkpoints/pretrain/latest.pt \
        --target-checkpoint /path/to/a/larger/model.pt --tokenizer-dir kupe-tokenizer \
        --corpus-dir corpus
"""
from __future__ import annotations

import argparse
import glob
import json
import os

import torch

from kupe_model.config import KupeSparkConfig
from kupe_model.data import PackedTextDataset
from kupe_model.env import autocast_dtype, device_auto, load_env, log
from kupe_model.modeling import KupeSparkForCausalLM
from kupe_tokenizer.hf_wrapper import KupeTokenizer


def _load(checkpoint: str | None, tokenizer: KupeTokenizer, seq_len: int, device: str) -> KupeSparkForCausalLM:
    cfg = KupeSparkConfig(vocab_size=tokenizer.vocab_size, max_position_embeddings=seq_len,
                          pad_token_id=tokenizer.pad_token_id, bos_token_id=tokenizer.bos_token_id,
                          eos_token_id=tokenizer.eos_token_id)
    model = KupeSparkForCausalLM(cfg).to(device)
    if checkpoint and os.path.exists(checkpoint):
        ckpt = torch.load(checkpoint, map_location=device)
        model.load_state_dict(ckpt["model"])
    model.eval()
    return model


@torch.no_grad()
def top1_agreement(draft, target, input_ids: torch.Tensor, device: str, dtype) -> torch.Tensor:
    """Per-position boolean: does draft's greedy next-token == target's, when
    BOTH see the same real prefix (teacher forcing on the ground-truth
    sequence, not on the draft's own possibly-wrong continuation — this
    isolates raw token-prediction agreement from acceptance-cascade effects)."""
    with torch.autocast(device_type=device if device != "mps" else "cpu", dtype=dtype, enabled=dtype != torch.float32):
        d_logits = draft(input_ids).logits[:, :-1, :]
        t_logits = target(input_ids).logits[:, :-1, :]
    return (d_logits.argmax(-1) == t_logits.argmax(-1))


@torch.no_grad()
def expected_accepted_tokens(agreement: torch.Tensor, gamma: int) -> float:
    """Given the per-position agreement sequence, the expected number of
    tokens accepted in a gamma-token speculative block is the expected
    length of the leading run of `True`s within each non-overlapping block
    of gamma positions (a real run-length count over real agreement data,
    not a geometric-distribution assumption)."""
    b, n = agreement.shape
    usable = (n // gamma) * gamma
    if usable == 0:
        return 0.0
    blocks = agreement[:, :usable].reshape(b, -1, gamma)
    accepted = torch.zeros(blocks.shape[0], blocks.shape[1])
    for g in range(gamma):
        still_matching = blocks[:, :, :g + 1].all(dim=-1)
        accepted += still_matching.float()
    return accepted.mean().item()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tokenizer-dir", default="kupe-tokenizer")
    ap.add_argument("--corpus-dir", default="corpus")
    ap.add_argument("--seq-len", type=int, default=256)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--max-blocks", type=int, default=50)
    ap.add_argument("--gammas", type=int, nargs="+", default=[2, 4, 8])
    ap.add_argument("--self-test", action="store_true",
                    help="use the SAME checkpoint as draft and target (sanity check: expect ~100%% agreement)")
    ap.add_argument("--checkpoint", default=None, help="used for --self-test")
    ap.add_argument("--draft-checkpoint", default=None)
    ap.add_argument("--target-checkpoint", default=None)
    ap.add_argument("--out", default=None)
    ap.add_argument("--device", default=None)
    args = ap.parse_args()

    load_env()
    device = args.device or device_auto()
    dtype = autocast_dtype(device)
    tokenizer = KupeTokenizer.from_pretrained(args.tokenizer_dir)

    if args.self_test:
        draft = _load(args.checkpoint, tokenizer, args.seq_len, device)
        target = draft
        log.info("self-test: draft and target are the SAME model -> agreement should be ~100%%")
    else:
        draft = _load(args.draft_checkpoint, tokenizer, args.seq_len, device)
        target = _load(args.target_checkpoint, tokenizer, args.seq_len, device)

    files = sorted(f for f in glob.glob(os.path.join(args.corpus_dir, "*.txt")) if not f.endswith("_heldout.txt"))
    dataset = PackedTextDataset(args.corpus_dir, tokenizer, args.seq_len, files=files)
    loader = torch.utils.data.DataLoader(dataset, batch_size=args.batch_size, shuffle=True)

    all_agreements = []
    n_blocks = 0
    for batch in loader:
        input_ids = batch["input_ids"].to(device)
        agreement = top1_agreement(draft, target, input_ids, device, dtype)
        all_agreements.append(agreement.cpu())
        n_blocks += input_ids.shape[0]
        if n_blocks >= args.max_blocks:
            break

    agreement = torch.cat(all_agreements, dim=0)
    top1 = agreement.float().mean().item()
    log.info("evaluated on %d blocks (%d tokens each): top-1 agreement = %.2f%%",
             agreement.shape[0], args.seq_len, top1 * 100)

    results = {"top1_agreement": top1, "num_blocks": agreement.shape[0], "seq_len": args.seq_len,
              "expected_accepted_tokens": {}}
    for gamma in args.gammas:
        exp_acc = expected_accepted_tokens(agreement, gamma)
        results["expected_accepted_tokens"][str(gamma)] = exp_acc
        log.info("gamma=%d: expected accepted tokens/target-pass = %.2f/%d (%.1f%% of block)",
                 gamma, exp_acc, gamma, 100 * exp_acc / gamma)

    if args.out:
        os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
        with open(args.out, "w") as f:
            json.dump(results, f, indent=2)
        log.info("wrote %s", args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
