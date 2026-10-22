"""Pull a real multilingual text sample from Wikipedia (wikimedia/wikipedia,
dump 20231101) to train kupe-tokenizer on, and to hold out a disjoint slice
for the fertility benchmark.

Uses random-access Parquet reads over HTTP (via fsspec) to pull just a
handful of row groups per language WITHOUT downloading the full dump shard
(shards run 50MB-450MB; we only want a few thousand articles per language).

    python -m kupe_tokenizer.prepare_corpus --row-groups-per-lang 2

Writes one text file per language under --out-dir, one article per line
(newlines inside an article collapsed), plus a manifest.json with per-file
article/byte/word counts. The LAST article in each language's sample is
held out into a separate *_heldout.txt file, used later by
fertility_benchmark.py so the benchmark never scores the tokenizer on text
it was trained on.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import time

import fsspec
import pyarrow.parquet as pq
from huggingface_hub import HfApi, hf_hub_url

from .languages import LANGUAGES, WIKI_CONFIG

WS_RE = re.compile(r"\s+")


def _first_shards(api: HfApi, code: str, n: int) -> list[str]:
    files = api.list_repo_files("wikimedia/wikipedia", repo_type="dataset")
    prefix = f"{WIKI_CONFIG[code]}/"
    shards = sorted(f for f in files if f.startswith(prefix) and f.endswith(".parquet"))
    return shards[:n]


def _clean_article(text: str) -> str:
    return WS_RE.sub(" ", text).strip()


def fetch_language_sample(code: str, row_groups: int, max_articles: int) -> list[str]:
    api = HfApi()
    shards = _first_shards(api, code, n=1)
    if not shards:
        raise RuntimeError(f"no wikipedia shards found for language '{code}'")
    url = hf_hub_url("wikimedia/wikipedia", shards[0], repo_type="dataset")

    fs = fsspec.filesystem("https")
    articles: list[str] = []
    with fs.open(url, "rb") as f:
        pf = pq.ParquetFile(f)
        n_groups = min(row_groups, pf.num_row_groups)
        for g in range(n_groups):
            table = pf.read_row_group(g, columns=["title", "text"])
            for text in table.column("text"):
                cleaned = _clean_article(str(text))
                if len(cleaned) > 200:  # skip stubs
                    articles.append(cleaned)
                if len(articles) >= max_articles:
                    return articles
    return articles


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", default="corpus")
    ap.add_argument("--row-groups-per-lang", type=int, default=2,
                    help="parquet row groups to read per language (~1000 articles/group)")
    ap.add_argument("--max-articles-per-lang", type=int, default=1500)
    ap.add_argument("--heldout-articles", type=int, default=100,
                    help="articles per language reserved for the fertility benchmark")
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    manifest = {}

    for code, name in LANGUAGES.items():
        t0 = time.time()
        articles = fetch_language_sample(code, args.row_groups_per_lang, args.max_articles_per_lang)
        heldout_n = min(args.heldout_articles, max(len(articles) // 10, 1))
        train_articles, heldout_articles = articles[:-heldout_n], articles[-heldout_n:]

        train_path = os.path.join(args.out_dir, f"{code}.txt")
        heldout_path = os.path.join(args.out_dir, f"{code}_heldout.txt")
        with open(train_path, "w") as f:
            f.write("\n".join(train_articles))
        with open(heldout_path, "w") as f:
            f.write("\n".join(heldout_articles))

        train_words = sum(len(a.split()) for a in train_articles)
        train_bytes = os.path.getsize(train_path)
        manifest[code] = {
            "language": name,
            "train_articles": len(train_articles),
            "heldout_articles": len(heldout_articles),
            "train_words": train_words,
            "train_bytes": train_bytes,
            "source": f"wikimedia/wikipedia:{WIKI_CONFIG[code]} (dump 20231101), shard 0",
        }
        print(f"{code:>3} {name:<10} {len(train_articles):5d} train / {len(heldout_articles):4d} heldout "
             f"articles, {train_words:8,d} words, {train_bytes/1e6:6.2f} MB  ({time.time()-t0:.1f}s)")

    with open(os.path.join(args.out_dir, "manifest.json"), "w") as f:
        json.dump(manifest, f, indent=2)
    print(f"\nwrote corpus + manifest.json to {args.out_dir}/")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
