#!/usr/bin/env python3
"""Push code, the trained kupe-tokenizer, and reports to the private HF repo.

Does NOT push corpus/ (regeneratable from Wikipedia via
kupe_tokenizer/prepare_corpus.py — no reason to re-host a Wikipedia mirror)
or checkpoints/ (left as a local/opt-in push — see --push-checkpoint if you
specifically want a checkpoint uploaded; not automatic, since a checkpoint
can be many hundreds of MB and an early/short-run one shouldn't be uploaded
silently next to code that makes no claim about it being a finished model).

    python scripts/02_push_to_hub.py
    python scripts/02_push_to_hub.py --push-checkpoint checkpoints/pretrain/latest.pt
"""
from __future__ import annotations

import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from kupe_model.env import ensure_repo, hf_owner, hf_token, load_env, log, upload_file, upload_folder  # noqa: E402

REPO_NAME = "kupe-spark2.0-150m"
CODE_DIRS = ["kupe_model", "kupe_tokenizer", "scripts", "configs", "data"]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--push-checkpoint", default=None, help="optionally also push one checkpoint .pt file")
    args = ap.parse_args()

    load_env()
    if not hf_token():
        log.error("HF_TOKEN missing — put it in .env"); return 1

    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    repo_id = f"{hf_owner()}/{REPO_NAME}"
    ensure_repo(repo_id, "model", private=True)

    upload_file(os.path.join(root, "README.md"), repo_id, "model", "README.md", "docs: README / model card")
    if os.path.exists(os.path.join(root, "requirements.txt")):
        upload_file(os.path.join(root, "requirements.txt"), repo_id, "model", "requirements.txt", "docs: requirements")

    for d in CODE_DIRS:
        path = os.path.join(root, d)
        if os.path.isdir(path):
            upload_folder(path, repo_id, "model", path_in_repo=d, commit_message=f"code: {d}/",
                         ignore_patterns=["__pycache__/*", "*.pyc"])

    tok_dir = os.path.join(root, "kupe-tokenizer")
    if os.path.isdir(tok_dir):
        upload_folder(tok_dir, repo_id, "model", path_in_repo="kupe-tokenizer",
                     commit_message="tokenizer: trained kupe-tokenizer + fertility/corpus reports")

    if args.push_checkpoint and os.path.exists(args.push_checkpoint):
        rel = os.path.relpath(args.push_checkpoint, root)
        upload_file(args.push_checkpoint, repo_id, "model", rel, f"checkpoint: {rel}")
        log.info("pushed checkpoint: %s", rel)

    print(f"\n  pushed to: https://huggingface.co/{repo_id}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
