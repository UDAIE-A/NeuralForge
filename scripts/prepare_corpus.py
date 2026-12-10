"""Build a deduplicated train/validation corpus that does not leak.

WHY THIS EXISTS

`data.py` splits the corpus at a character offset (int(len * (1 - val_fraction))).
That is only a valid holdout if the corpus contains each piece of text once. It does
not. Measured on the corpora shipped in data/:

    data/pretrain_100mb.txt   103 MB, 159,852 documents, 63.7% duplicate instances
      -> 100.0% of validation lines also appear in the training half
      -> 100.0% of validation 12-grams appear in the training half

Every held-out loss reported on this project was therefore measured on text the model
had already trained on. Perplexity 2.17 is a memorization number, and it cannot detect
a model that has collapsed. Deduplicating first is what makes the number mean anything.

Two properties are required for a validation split to be informative:
  1. no document appears in both halves
  2. the split falls BETWEEN documents, never through the middle of one

WHAT IT DOES

  - reads input as blank-line-separated documents, streaming
  - removes exact duplicates (on a whitespace-normalized key, so reformatting
    does not defeat it) and near-duplicates (word-shingle containment)
  - drops heavily repeated boilerplate templates
  - assigns whole documents to train/val
  - VERIFIES no overlap survived, and exits non-zero if it did
  - writes train.txt, val.txt and report.json

USAGE

    python scripts/prepare_corpus.py --input data/pretrain_100mb.txt \
        --out-dir data/prepared --val-fraction 0.02

    # report only, write nothing
    python scripts/prepare_corpus.py --input data/pretrain_100mb.txt --dry-run

    # mix several corpora, as train.py --config does
    python scripts/prepare_corpus.py \
        --input data/pretrain_100mb.txt data/combined_conv.txt \
        --out-dir data/prepared

THEN

    python train.py --config configs/retrain_v2.json \
        --data data/prepared/train.txt --val-data data/prepared/val.txt
"""
from __future__ import annotations

import argparse
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "scripts"))
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(errors="replace")

from dedup_lib import dedup_documents, iter_documents, verify_split


def load_documents(paths):
    docs = []
    for p in paths:
        if not os.path.isfile(p):
            print(f"  !! missing input, skipped: {p}")
            continue
        before = len(docs)
        docs.extend(iter_documents(p))
        print(f"  read {os.path.basename(p):<34} {len(docs) - before:>8,} documents")
    return docs


def split_documents(docs, val_fraction, seed=1234):
    """Assign whole documents to val. Deterministic and independent of input order."""
    import random
    n_val = int(len(docs) * val_fraction)
    idx = list(range(len(docs)))
    random.Random(seed).shuffle(idx)
    val_idx = set(idx[:n_val])
    train = [d for i, d in enumerate(docs) if i not in val_idx]
    val = [d for i, d in enumerate(docs) if i in val_idx]
    return train, val


def main():
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--input", nargs="+", required=True,
                    help="one or more corpus text files")
    ap.add_argument("--out-dir", default="data/prepared",
                    help="where train.txt / val.txt / report.json are written")
    ap.add_argument("--val-fraction", type=float, default=0.02,
                    help="fraction of DOCUMENTS held out (default 0.02)")
    ap.add_argument("--seed", type=int, default=1234)
    ap.add_argument("--no-near-dedup", action="store_true",
                    help="exact dedup only; much faster, misses template clones")
    ap.add_argument("--min-overlap", type=float, default=0.5,
                    help="shingle containment above which two docs are duplicates")
    ap.add_argument("--drop-boilerplate", type=int, default=3,
                    help="drop documents whose 80-char prefix recurs more than this "
                         "often; 0 disables")
    ap.add_argument("--dry-run", action="store_true",
                    help="report only, write nothing")
    a = ap.parse_args()

    print("=" * 70)
    print("  prepare_corpus - deduplicated, non-leaking train/val split")
    print("=" * 70)
    print(f"  inputs : {', '.join(a.input)}")
    print(f"  val    : {a.val_fraction:.3f} of DOCUMENTS (seed {a.seed})")
    print(f"  dedup  : near={'off' if a.no_near_dedup else 'on'} "
          f"overlap>={a.min_overlap} boilerplate>{a.drop_boilerplate}")
    print()

    docs = load_documents(a.input)
    if not docs:
        print("\n  no documents read; nothing to do")
        return 1
    total_in = sum(len(d) for d in docs)
    print(f"  input  : {len(docs):,} documents / {total_in:,} chars\n")

    print("  deduplicating (slowest step on a large corpus)...\n")
    kept, stats = dedup_documents(
        docs, near=not a.no_near_dedup, min_overlap=a.min_overlap,
        drop_boilerplate=a.drop_boilerplate)
    total_kept = sum(len(d) for d in kept)
    removed = stats["input_documents"] - stats["kept_documents"]
    print(f"  removed {removed:,} of {len(docs):,} documents")
    print(f"    exact duplicates : {stats['removed_exact_duplicates']:,}")
    print(f"    near duplicates  : {stats['removed_near_duplicates']:,}")
    print(f"    boilerplate      : {stats['removed_boilerplate']:,}")
    print(f"  kept   : {len(kept):,} documents / {total_kept:,} chars "
          f"({total_kept / max(1, total_in):.1%} of input bytes)")
    print(f"          {len(kept) / max(1, len(docs)):.1%} of documents were new\n")

    train_docs, val_docs = split_documents(kept, a.val_fraction, a.seed)
    train_chars = sum(len(d) for d in train_docs)
    val_chars = sum(len(d) for d in val_docs)
    print(f"  split  : {len(train_docs):,} train ({train_chars:,} chars) / "
          f"{len(val_docs):,} val ({val_chars:,} chars)")

    ok, detail = verify_split(train_docs, val_docs)
    print("\n  leakage check")
    for k, v in detail.items():
        print(f"    {k:<32} {v:,}" if isinstance(v, int) else
              f"    {k:<32} {v}")
    print(f"  -> {'PASS: no train/val leakage' if ok else 'FAIL: leakage present'}")

    report = {
        "inputs": a.input,
        "seed": a.seed,
        "val_fraction": a.val_fraction,
        "near_dedup": not a.no_near_dedup,
        "min_overlap": a.min_overlap,
        "drop_boilerplate": a.drop_boilerplate,
        "input_documents": len(docs),
        "input_chars": total_in,
        "output_documents": len(kept),
        "output_chars": total_kept,
        "train_documents": len(train_docs),
        "train_chars": train_chars,
        "val_documents": len(val_docs),
        "val_chars": val_chars,
        "dedup": stats,
        "leakage_check": detail,
        "leakage_free": ok,
    }

    if a.dry_run:
        print("\n  --dry-run: nothing written")
        return 0 if ok else 2

    os.makedirs(a.out_dir, exist_ok=True)
    tr = os.path.join(a.out_dir, "train.txt")
    va = os.path.join(a.out_dir, "val.txt")
    rp = os.path.join(a.out_dir, "report.json")

    # Blank-line separated, so documents stay separable and a v2 tokenizer still
    # sees real newlines - chat corpora depend on them.
    with open(tr, "w", encoding="utf-8") as f:
        f.write("\n\n".join(train_docs) + "\n")
    with open(va, "w", encoding="utf-8") as f:
        f.write("\n\n".join(val_docs) + "\n")
    report["train_path"] = tr
    report["val_path"] = va
    with open(rp, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    print(f"\n  wrote {tr}  ({os.path.getsize(tr) / 1e6:.1f} MB)")
    print(f"  wrote {va}  ({os.path.getsize(va) / 1e6:.1f} MB)")
    print(f"  wrote {rp}")

    if not ok:
        print("\n  *** split is NOT leakage-free; do not trust its val loss ***")
        return 2

    print("\n  train on it with both halves explicit:")
    print(f"    python train.py --config configs/retrain_v2.json "
          f"--data {tr} --val-data {va}")
    return 0


if __name__ == "__main__":
    sys.exit(main())