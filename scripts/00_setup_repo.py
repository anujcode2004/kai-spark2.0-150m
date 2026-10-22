#!/usr/bin/env python3
"""Create the private HF repo for kupe-spark2.0-150m and verify credentials.
Idempotent — safe to re-run.

    python scripts/00_setup_repo.py
"""
from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from kupe_model.env import ensure_repo, hf_owner, hf_token, load_env, log  # noqa: E402

REPO_NAME = "kupe-spark2.0-150m"


def main() -> int:
    load_env()
    owner = hf_owner()
    if not hf_token():
        log.error("HF_TOKEN missing — put it in .env"); return 1

    from huggingface_hub import whoami
    me = whoami(token=hf_token())
    log.info("authenticated as %s", me.get("name"))

    repo_id = f"{owner}/{REPO_NAME}"
    ensure_repo(repo_id, "model", private=True)

    if os.environ.get("WANDB_API_KEY"):
        log.info("W&B key present -> project %s", os.environ.get("WANDB_PROJECT", "kupe-spark2.0-150m"))
    else:
        log.warning("WANDB_API_KEY missing -> training will print metrics only, no W&B logging")

    print(f"\n  repo (private): https://huggingface.co/{repo_id}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
