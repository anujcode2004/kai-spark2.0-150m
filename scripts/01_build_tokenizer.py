#!/usr/bin/env python3
"""Build kupe-tokenizer end to end: pull a real multilingual Wikipedia
sample, train the SentencePiece BPE tokenizer on it, benchmark its fertility
against the real Nandi-Mini-150M tokenizer on held-out text, and write the
corpus language-distribution report.

    python scripts/01_build_tokenizer.py --vocab-size 64000
"""
from __future__ import annotations

import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from kupe_model.env import load_env, log  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--corpus-dir", default="corpus")
    ap.add_argument("--out-dir", default="kupe-tokenizer")
    ap.add_argument("--vocab-size", type=int, default=64_000)
    ap.add_argument("--row-groups-per-lang", type=int, default=2)
    ap.add_argument("--max-articles-per-lang", type=int, default=1500)
    ap.add_argument("--skip-corpus-fetch", action="store_true",
                    help="reuse an existing corpus/ dir instead of re-downloading")
    args = ap.parse_args()

    load_env()
    from kupe_tokenizer import corpus_stats, fertility_benchmark, prepare_corpus, train_tokenizer

    if not args.skip_corpus_fetch:
        log.info("=== 1/4: pulling real multilingual corpus from Wikipedia ===")
        sys.argv = ["prepare_corpus", "--out-dir", args.corpus_dir,
                   "--row-groups-per-lang", str(args.row_groups_per_lang),
                   "--max-articles-per-lang", str(args.max_articles_per_lang)]
        prepare_corpus.main()
    else:
        log.info("=== 1/4: skipped (--skip-corpus-fetch) ===")

    log.info("=== 2/4: training kupe-tokenizer (SentencePiece BPE) ===")
    sys.argv = ["train_tokenizer", "--corpus-dir", args.corpus_dir, "--out-dir", args.out_dir,
               "--vocab-size", str(args.vocab_size)]
    train_tokenizer.main()

    log.info("=== 3/4: fertility benchmark vs. Nandi-Mini-150M tokenizer ===")
    sys.argv = ["fertility_benchmark", "--corpus-dir", args.corpus_dir,
               "--kupe-tokenizer-dir", args.out_dir]
    fertility_benchmark.main()

    log.info("=== 4/4: corpus language-distribution report ===")
    sys.argv = ["corpus_stats", "--corpus-dir", args.corpus_dir, "--kupe-tokenizer-dir", args.out_dir]
    corpus_stats.main()

    log.info("done. see %s/ for the tokenizer + reports.", args.out_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
