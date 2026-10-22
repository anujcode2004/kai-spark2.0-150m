#!/usr/bin/env python3
"""From-scratch pretraining loop for kupe-spark2.0-150m.

    python -m kupe_model.train_pretrain --corpus-dir corpus --tokenizer-dir kupe-tokenizer \
        --out-dir checkpoints/pretrain --max-steps 2000 --device mps

AdamW, linear warmup + cosine decay, gradient accumulation, gradient
clipping, autocast mixed precision (bf16 on CUDA, fp32 elsewhere — bf16 has
no fast CPU/MPS kernel), checkpoint save/resume, optional W&B logging. Every
metric printed/logged/checkpointed here comes from an actual forward/backward
pass over real tokenized text — nothing in this file synthesizes numbers.
"""
from __future__ import annotations

import argparse
import csv
import math
import os
import time

import torch
from torch.utils.data import DataLoader

from kupe_model.config import KupeSparkConfig
from kupe_model.data import PackedTextDataset, pretrain_collate, train_val_split
from kupe_model.env import autocast_dtype, device_auto, init_wandb, load_env, log
from kupe_model.modeling import KupeSparkForCausalLM
from kupe_tokenizer.hf_wrapper import KupeTokenizer


def build_lr_schedule(warmup_steps: int, total_steps: int, min_ratio: float):
    def lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return (step + 1) / max(warmup_steps, 1)
        prog = min((step - warmup_steps) / max(total_steps - warmup_steps, 1), 1.0)
        cos = 0.5 * (1 + math.cos(math.pi * prog))
        return min_ratio + (1 - min_ratio) * cos
    return lr_lambda


def build_optimizer(model: torch.nn.Module, lr: float, weight_decay: float, betas, eps: float):
    decay, no_decay = [], []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        (decay if p.ndim >= 2 else no_decay).append(p)
    groups = [
        {"params": decay, "weight_decay": weight_decay},
        {"params": no_decay, "weight_decay": 0.0},
    ]
    return torch.optim.AdamW(groups, lr=lr, betas=betas, eps=eps)


def save_checkpoint(out_dir: str, step: int, model, optimizer, scheduler, cfg: KupeSparkConfig):
    os.makedirs(out_dir, exist_ok=True)
    ckpt = {
        "step": step,
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "scheduler": scheduler.state_dict(),
        "config": cfg.__dict__,
    }
    path = os.path.join(out_dir, "latest.pt")
    torch.save(ckpt, path)
    return path


def load_checkpoint(out_dir: str, model, optimizer, scheduler, map_location: str) -> int:
    path = os.path.join(out_dir, "latest.pt")
    if not os.path.exists(path):
        return 0
    ckpt = torch.load(path, map_location=map_location)
    model.load_state_dict(ckpt["model"])
    optimizer.load_state_dict(ckpt["optimizer"])
    scheduler.load_state_dict(ckpt["scheduler"])
    log.info("resumed from %s at step %d", path, ckpt["step"])
    return ckpt["step"]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--corpus-dir", default="corpus")
    ap.add_argument("--tokenizer-dir", default="kupe-tokenizer")
    ap.add_argument("--out-dir", default="checkpoints/pretrain")
    ap.add_argument("--seq-len", type=int, default=1024)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--grad-accum", type=int, default=4)
    ap.add_argument("--max-steps", type=int, default=2000)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--min-lr-ratio", type=float, default=0.1)
    ap.add_argument("--warmup-ratio", type=float, default=0.02)
    ap.add_argument("--weight-decay", type=float, default=0.1)
    ap.add_argument("--grad-clip", type=float, default=1.0)
    ap.add_argument("--val-frac", type=float, default=0.02)
    ap.add_argument("--eval-every", type=int, default=100)
    ap.add_argument("--save-every", type=int, default=200)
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
        max_position_embeddings=args.seq_len,
        pad_token_id=tokenizer.pad_token_id,
        bos_token_id=tokenizer.bos_token_id,
        eos_token_id=tokenizer.eos_token_id,
    )
    model = KupeSparkForCausalLM(cfg).to(device)
    log.info("model: %.1fM params, %d effective layers", model.num_parameters() / 1e6, cfg.effective_layers)

    log.info("tokenizing + packing corpus from %s (seq_len=%d)...", args.corpus_dir, args.seq_len)
    dataset = PackedTextDataset(args.corpus_dir, tokenizer, args.seq_len)
    train_ds, val_ds = train_val_split(dataset, args.val_frac, seed=args.seed)
    log.info("%d train blocks / %d val blocks (%d tokens each)", len(train_ds), len(val_ds), args.seq_len)

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True,
                              collate_fn=pretrain_collate, drop_last=True)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False,
                            collate_fn=pretrain_collate, drop_last=False)

    optimizer = build_optimizer(model, args.lr, args.weight_decay, (0.9, 0.95), 1e-8)
    warmup_steps = max(int(args.max_steps * args.warmup_ratio), 1)
    lr_lambda = build_lr_schedule(warmup_steps, args.max_steps, args.min_lr_ratio)
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

    start_step = load_checkpoint(args.out_dir, model, optimizer, scheduler, device)

    os.makedirs(args.out_dir, exist_ok=True)
    csv_path = os.path.join(args.out_dir, "train_log.csv")
    csv_is_new = not os.path.exists(csv_path)
    csv_file = open(csv_path, "a", newline="")
    csv_writer = csv.writer(csv_file)
    if csv_is_new:
        csv_writer.writerow(["step", "tokens_seen", "train_loss", "val_loss", "lr",
                            "grad_norm", "tokens_per_sec", "wall_time_s"])

    run = init_wandb(f"pretrain-{int(time.time())}", config=vars(args), tags=["pretrain"]) if args.wandb else None

    def evaluate() -> float:
        model.eval()
        losses = []
        with torch.no_grad():
            for i, batch in enumerate(val_loader):
                if i >= 20:  # cap eval cost
                    break
                batch = {k: v.to(device) for k, v in batch.items()}
                with torch.autocast(device_type=device if device != "mps" else "cpu", dtype=dtype, enabled=dtype != torch.float32):
                    out = model(**batch)
                losses.append(out.loss.item())
        model.train()
        return sum(losses) / max(len(losses), 1)

    model.train()
    step = start_step
    tokens_per_step = args.batch_size * args.grad_accum * args.seq_len
    train_iter = iter(train_loader)
    t_start = time.time()
    running_loss = 0.0

    while step < args.max_steps:
        step_t0 = time.time()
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
        running_loss = accum_loss

        if step % args.log_every == 0 or step == args.max_steps:
            elapsed = time.time() - t_start
            tok_s = (step - start_step) * tokens_per_step / max(elapsed, 1e-6)
            lr_now = scheduler.get_last_lr()[0]
            val_loss = ""
            if step % args.eval_every == 0 or step == args.max_steps:
                val_loss = evaluate()
                log.info("step %6d | loss %.4f | val %.4f | lr %.2e | %.0f tok/s",
                        step, running_loss, val_loss, lr_now, tok_s)
            else:
                log.info("step %6d | loss %.4f | lr %.2e | %.0f tok/s", step, running_loss, lr_now, tok_s)

            csv_writer.writerow([step, step * tokens_per_step, round(running_loss, 4),
                                round(val_loss, 4) if val_loss != "" else "",
                                lr_now, float(grad_norm), round(tok_s, 1), round(elapsed, 1)])
            csv_file.flush()
            if run is not None:
                import wandb
                payload = {"train/loss": running_loss, "train/lr": lr_now,
                          "train/grad_norm": float(grad_norm), "train/tokens_per_sec": tok_s}
                if val_loss != "":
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
