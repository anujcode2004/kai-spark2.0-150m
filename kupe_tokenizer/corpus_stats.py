"""Report the real language distribution and other corpus metadata for the
data kupe-tokenizer was trained on (from corpus/manifest.json, written by
prepare_corpus.py) and the fertility benchmark results (from
fertility_benchmark.py). Produces a markdown table + a bar chart — all
numbers pulled directly from those two files, nothing recomputed/assumed.

    python -m kupe_tokenizer.corpus_stats --corpus-dir corpus --kupe-tokenizer-dir kupe-tokenizer
"""
from __future__ import annotations

import argparse
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--corpus-dir", default="corpus")
    ap.add_argument("--kupe-tokenizer-dir", default="kupe-tokenizer")
    ap.add_argument("--out-dir", default="kupe-tokenizer")
    args = ap.parse_args()

    with open(os.path.join(args.corpus_dir, "manifest.json")) as f:
        manifest = json.load(f)
    fert_path = os.path.join(args.kupe_tokenizer_dir, "fertility_report.json")
    fertility = json.load(open(fert_path))["results"] if os.path.exists(fert_path) else {}

    total_words = sum(m["train_words"] for m in manifest.values())
    total_bytes = sum(m["train_bytes"] for m in manifest.values())
    total_articles = sum(m["train_articles"] for m in manifest.values())

    rows = []
    for code, m in manifest.items():
        pct = 100.0 * m["train_words"] / total_words
        fert = fertility.get(code, {}).get("kupe_tokenizer", {}).get("fertility")
        rows.append((code, m["language"], m["train_articles"], m["train_words"],
                    m["train_bytes"], pct, fert))
    rows.sort(key=lambda r: -r[3])

    md = ["# kupe-tokenizer training corpus — language distribution",
         "",
         f"Source: `wikimedia/wikipedia` (dump 20231101), one shard sampled per language "
         f"(see each language's `source` field in `corpus/manifest.json` for the exact shard).",
         "",
         f"**Total: {total_articles:,} articles, {total_words:,} words, {total_bytes/1e6:.1f} MB "
         f"across {len(manifest)} languages.**",
         "",
         "| Language | Articles | Words | Size (MB) | % of corpus (by words) | kupe-tokenizer fertility (held-out) |",
         "|---|---:|---:|---:|---:|---:|"]
    for code, name, arts, words, nbytes, pct, fert in rows:
        fert_str = f"{fert:.3f}" if fert is not None else "n/a"
        md.append(f"| {name} ({code}) | {arts:,} | {words:,} | {nbytes/1e6:.2f} | {pct:.1f}% | {fert_str} |")

    md_path = os.path.join(args.out_dir, "corpus_distribution.md")
    with open(md_path, "w") as f:
        f.write("\n".join(md) + "\n")
    print(f"wrote {md_path}")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5.5))
    codes = [r[0] for r in rows]
    names = [r[1] for r in rows]
    words = [r[3] for r in rows]
    colors = plt.cm.viridis([i / len(rows) for i in range(len(rows))])

    ax1.bar(names, words, color=colors)
    ax1.set_ylabel("training words")
    ax1.set_title("kupe-tokenizer corpus — words per language (real, measured)")
    ax1.tick_params(axis="x", rotation=45)
    for label in ax1.get_xticklabels():
        label.set_ha("right")

    ferts = [r[6] for r in rows if r[6] is not None]
    fert_names = [r[1] for r in rows if r[6] is not None]
    ax2.barh(fert_names, ferts, color=colors[:len(ferts)])
    ax2.set_xlabel("tokens per word (held-out set)")
    ax2.set_title("kupe-tokenizer fertility by language (real, measured)")
    ax2.invert_yaxis()

    fig.tight_layout()
    chart_path = os.path.join(args.out_dir, "corpus_distribution.png")
    fig.savefig(chart_path, dpi=140)
    plt.close(fig)
    print(f"wrote {chart_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
