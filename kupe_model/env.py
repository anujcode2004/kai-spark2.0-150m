"""Secrets, device selection, HF repo push, W&B init, logging. Shared by the
tokenizer scripts and the training/eval scripts.

Secrets come from .env (auto-loaded) OR exported env vars:
    HF_TOKEN, HF_OWNER, WANDB_API_KEY, WANDB_PROJECT, WANDB_ENTITY
"""
from __future__ import annotations

import logging
import os
import sys

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-7s | %(name)s | %(message)s",
    datefmt="%H:%M:%S",
    stream=sys.stdout,
)
log = logging.getLogger("kupe-spark2.0")

for _n in ("httpx", "urllib3", "filelock", "fsspec", "huggingface_hub",
           "huggingface_hub.hf_api", "wandb"):
    logging.getLogger(_n).setLevel(logging.WARNING)

_ENV_LOADED = False


def load_env() -> None:
    global _ENV_LOADED
    if _ENV_LOADED:
        return
    try:
        from dotenv import load_dotenv
        here = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), ".env")
        load_dotenv(here, override=False)
        load_dotenv(override=False)
    except Exception:
        pass
    _ENV_LOADED = True


def env_str(key: str, default: str | None = None) -> str | None:
    load_env()
    v = os.environ.get(key)
    return default if v is None or v == "" else v


# --------------------------------------------------------------------------- #
# Device
# --------------------------------------------------------------------------- #
def device_auto() -> str:
    import torch
    if torch.cuda.is_available():
        return "cuda"
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def autocast_dtype(device: str):
    import torch
    if device == "cuda" and torch.cuda.is_bf16_supported():
        return torch.bfloat16
    if device == "cuda":
        return torch.float16
    return torch.float32  # no fast bf16/fp16 kernel on CPU/MPS for a model this shape


# --------------------------------------------------------------------------- #
# Hugging Face
# --------------------------------------------------------------------------- #
def hf_token() -> str | None:
    return env_str("HF_TOKEN") or env_str("HUGGING_FACE_HUB_TOKEN")


def hf_owner() -> str:
    return env_str("HF_OWNER", "anuj-inavlabs")


def require_token() -> str:
    tok = hf_token()
    if not tok:
        raise RuntimeError("HF_TOKEN not set. Put it in .env or: export HF_TOKEN=hf_xxx")
    return tok


def ensure_repo(repo_id: str, repo_type: str = "model", private: bool = True) -> str:
    from huggingface_hub import create_repo
    create_repo(repo_id, repo_type=repo_type, token=require_token(),
                private=private, exist_ok=True)
    log.info("repo ready: %s (%s, private=%s)", repo_id, repo_type, private)
    return repo_id


def upload_file(local_path: str, repo_id: str, repo_type: str, path_in_repo: str,
                commit_message: str = "upload") -> None:
    from huggingface_hub import upload_file as _up
    _up(path_or_fileobj=local_path, path_in_repo=path_in_repo, repo_id=repo_id,
        repo_type=repo_type, token=require_token(), commit_message=commit_message)


def upload_folder(folder: str, repo_id: str, repo_type: str, path_in_repo: str = "",
                  commit_message: str = "upload", ignore_patterns=None) -> None:
    from huggingface_hub import upload_folder as _up
    _up(folder_path=folder, repo_id=repo_id, repo_type=repo_type,
        path_in_repo=path_in_repo, token=require_token(),
        commit_message=commit_message, ignore_patterns=ignore_patterns)
    log.info("pushed %s -> %s:%s", folder, repo_id, path_in_repo or "/")


# --------------------------------------------------------------------------- #
# W&B
# --------------------------------------------------------------------------- #
def init_wandb(run_name: str, config: dict | None = None, tags: list[str] | None = None,
              project_default: str = "kupe-spark2.0-150m"):
    load_env()
    if not os.environ.get("WANDB_API_KEY"):
        log.warning("WANDB_API_KEY not set -> wandb disabled (metrics still print/log to disk).")
        os.environ["WANDB_DISABLED"] = "true"
        return None
    try:
        import wandb
        project = os.environ.get("WANDB_PROJECT", project_default)
        entity = env_str("WANDB_ENTITY")
        return wandb.init(project=project, entity=entity, name=run_name,
                          config=config or {}, tags=tags or [],
                          resume="allow", id=run_name)
    except Exception as e:
        log.warning("wandb init failed (%s) -> continuing without it.", e)
        os.environ["WANDB_DISABLED"] = "true"
        return None
