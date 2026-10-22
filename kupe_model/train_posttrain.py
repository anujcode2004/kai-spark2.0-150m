#!/usr/bin/env python3
"""Post-training (conversational SFT) for kupe-spark2.0-150m.

Loads a pretrained checkpoint (or starts from random init if none is given,
for pipeline testing), fine-tunes on ChatML conversations with loss on
assistant turns only, via kupe_model.chat.render_and_mask.

    python -m kupe_model.train_posttrain --data data/example_conversations.jsonl \
        --tokenizer-dir kupe-tokenizer --init-from checkpoints/pretrain/latest.pt \
        --out-dir checkpoints/posttrain --max-steps 500 --device mps

Same optimizer / schedule / checkpoint machinery as train_pretrain.py — SFT
differs only in the dataset (ChatDataset + sft_collate, padded not packed)
and starting point (a pretrained checkpoint instead of random init).
"""
from __future__ import annotations

import argparse
import csv
import os
import time
from functools import partial

import torch
from torch.utils.data import DataLoader

from kupe_model.config import KupeSparkConfig
from kupe_model.data import ChatDataset, sft_collate, train_val_split
from kupe_model.env import autocast_dtype, device_auto, init_wandb, load_env, log
from kupe_model.modeling import KupeSparkForCausalLM
from kupe_model.train_pretrain import build_lr_schedule, build_optimizer, load_checkpoint, save_checkpoint
from kupe_tokenizer.hf_wrapper import KupeTokenizer


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/example_conversations.jsonl")
    ap.add_argument("--tokenizer-dir", default="kupe-tokenizer")
    ap.add_argument("--init-from", default=None, help="pretrained checkpoint .pt (omit to start random-init)")
    ap.add_argument("--out-dir", default="checkpoints/posttrain")
    ap.add_argument("--max-len", type=int, default=1024)
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--grad-accum", type=int, default=4)
    ap.add_argument("--max-steps", type=int, default=500)
    ap.add_argument("--lr", type=float, default=5e-5)
    ap.add_argument("--min-lr-ratio", type=float, default=0.1)
    ap.add_argument("--warmup-ratio", type=float, default=0.03)
    ap.add_argument("--weight-decay", type=float, default=0.1)
    ap.add_argument("--grad-clip", type=float, default=1.0)
    ap.add_argument("--val-frac", type=float, default=0.1)
    ap.add_argument("--eval-every", type=int, default=50)
    ap.add_argument("--save-every", type=int, default=100)
    ap.add_argument("--log-every", type=int, default=10)
    ap.add_argument("--device", default=None)
    ap.add_argument("--wandb", action="store_true")
    ap.add_argument("--seed", type=int, default=1337)
    args = ap.parse_args()

    load_env()
    torch.manual_seed(args.seed)
    device = args.device or device_auto()
    dtype = autocast_dtype(device)
    log.info("device=%s autocast_dtype=%s", device, dtype)

    tokenizer = KupeTokenizer.from_pretrained(args.tokenizer_dir)
    cfg = KupeSparkConfig(
        vocab_size=tokenizer.vocab_size,
        max_position_embeddings=args.max_len,
        pad_token_id=tokenizer.pad_token_id,
        bos_token_id=tokenizer.bos_token_id,
        eos_token_id=tokenizer.eos_token_id,
    )
    model = KupeSparkForCausalLM(cfg).to(device)

    if args.init_from and os.path.exists(args.init_from):
        ckpt = torch.load(args.init_from, map_location=device)
        model.load_state_dict(ckpt["model"])
        log.info("initialized from %s (pretrain step %d)", args.init_from, ckpt.get("step", -1))
    else:
        log.warning("no --init-from checkpoint given/found -> starting from RANDOM init "
                   "(fine for testing this script's correctness, not for a real SFT run)")

    dataset = ChatDataset(args.data, tokenizer, args.max_len)
    train_ds, val_ds = train_val_split(dataset, args.val_frac, seed=args.seed)
    log.info("%d train / %d val conversations", len(train_ds), len(val_ds))

    collate = partial(sft_collate, pad_id=tokenizer.pad_token_id)
    train_loader = DataLoader(train_ds, batch_size=min(args.batch_size, max(len(train_ds), 1)),
                              shuffle=True, collate_fn=collate, drop_last=False)
    val_loader = DataLoader(val_ds, batch_size=min(args.batch_size, max(len(val_ds), 1)),
                            shuffle=False, collate_fn=collate, drop_last=False)

    optimizer = build_optimizer(model, args.lr, args.weight_decay, (0.9, 0.95), 1e-8)
    warmup_steps = max(int(args.max_steps * args.warmup_ratio), 1)
    lr_lambda = build_lr_schedule(warmup_steps, args.max_steps, args.min_lr_ratio)
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

    os.makedirs(args.out_dir, exist_ok=True)
    csv_path = os.path.join(args.out_dir, "train_log.csv")
    csv_file = open(csv_path, "w", newline="")
    csv_writer = csv.writer(csv_file)
    csv_writer.writerow(["step", "train_loss", "val_loss", "lr", "grad_norm", "wall_time_s"])

    run = init_wandb(f"posttrain-{int(time.time())}", config=vars(args), tags=["posttrain"]) if args.wandb else None

    def evaluate() -> float:
        if len(val_ds) == 0:
            return float("nan")
        model.eval()
        losses = []
        with torch.no_grad():
            for batch in val_loader:
                batch = {k: v.to(device) for k, v in batch.items()}
                with torch.autocast(device_type=device if device != "mps" else "cpu", dtype=dtype, enabled=dtype != torch.float32):
                    out = model(**batch)
                losses.append(out.loss.item())
        model.train()
        return sum(losses) / max(len(losses), 1)

    model.train()
    step = 0
    train_iter = iter(train_loader)
    t_start = time.time()

    while step < args.max_steps:
        optimizer.zero_grad(set_to_none=True)
        accum_loss = 0.0
        for _ in range(args.grad_accum):
            try:
                batch = next(train_iter)
            except StopIteration:
                train_iter = iter(train_loader)
                batch = next(train_iter)
            batch = {k: v.to(device) for k, v in batch.items()}
            with torch.autocast(device_type=device if device != "mps" else "cpu", dtype=dtype, enabled=dtype != torch.float32):
                out = model(**batch)
                loss = out.loss / args.grad_accum
            loss.backward()
            accum_loss += out.loss.item() / args.grad_accum

        grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
        optimizer.step()
        scheduler.step()
        step += 1

        if step % args.log_every == 0 or step == args.max_steps:
            val_loss = evaluate() if (step % args.eval_every == 0 or step == args.max_steps) else float("nan")
            lr_now = scheduler.get_last_lr()[0]
            log.info("step %5d | loss %.4f | val %.4f | lr %.2e", step, accum_loss, val_loss, lr_now)
            csv_writer.writerow([step, round(accum_loss, 4),
                                round(val_loss, 4) if val_loss == val_loss else "",
                                lr_now, float(grad_norm), round(time.time() - t_start, 1)])
            csv_file.flush()
            if run is not None:
                import wandb
                payload = {"train/loss": accum_loss, "train/lr": lr_now, "train/grad_norm": float(grad_norm)}
                if val_loss == val_loss:
                    payload["val/loss"] = val_loss
                wandb.log(payload, step=step)

        if step % args.save_every == 0 or step == args.max_steps:
            path = save_checkpoint(args.out_dir, step, model, optimizer, scheduler, cfg)
            log.info("checkpoint saved: %s", path)

    csv_file.close()
    if run is not None:
        run.finish()
    log.info("done. %d steps, log at %s", step, csv_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
