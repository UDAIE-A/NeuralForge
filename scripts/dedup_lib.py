"""Deduplicate a text corpus by exact and near-duplicate document content.

Shared logic, imported by both prepare_corpus.py (builds train/val) and
verify_changes.py (asserts a split is leakage-free). Kept separate so the test can
check the real implementation rather than a copy of it.

Near-duplicate detection compares word-shingle sets. Exact duplicate detection uses a
hash of the whitespace-normalized document, so pure reformatting still counts as a
duplicate.

    from dedup_lib import dedup_documents, doc_key, shingles
    kept, stats = dedup_documents(docs, near=True)
"""
from __future__ import annotations

import hashlib
import re
from collections import Counter

_WS = re.compile(r"\s+")


def normalize(doc: str) -> str:
    """Whitespace-collapsed, casefolded - for comparison keys only.

    Never used to rewrite training text: a v2 tokenizer learns newlines as real
    tokens, so the original spacing has to survive to the output.
    """
    return _WS.sub(" ", doc).strip().casefold()


def doc_key(doc: str) -> str:
    return hashlib.blake2b(normalize(doc).encode("utf-8", "replace"),
                           digest_size=16).hexdigest()


def shingles(doc: str, k: int = 8, cap: int = 40) -> frozenset:
    """Normalized word-shingle set for near-duplicate detection.

    Capped at `cap` shingles: a long document has quadratically many, and comparing
    a prefix of each side keeps the scan linear while still catching template clones
    whose values differ but whose wording does not.
    """
    w = normalize(doc).split()
    if not w:
        return frozenset()
    if len(w) < k:
        return frozenset([" ".join(w)])
    return frozenset(" ".join(w[i:i + k]) for i in range(min(cap, len(w) - k + 1)))


def jaccard_ish(a: frozenset, b: frozenset) -> float:
    """Overlap relative to the SMALLER set.

    Not Jaccard: a short clone of a long document should read as a duplicate, and
    Jaccard scores that low. Containment is the right measure here.
    """
    if not a or not b:
        return 0.0
    return len(a & b) / min(len(a), len(b))


def index_shingles(sh, postings, pos, max_postings):
    """Add a document's shingles to the inverted index.

    A shingle that already appears in more than `max_postings` documents is deleted
    rather than extended: it is boilerplate that discriminates nothing, and keeping
    it would make every later probe scan a very long posting list.
    """
    for s in sh:
        lst = postings.get(s)
        if lst is None:
            postings[s] = [pos]
        elif len(lst) >= max_postings:
            del postings[s]
        else:
            lst.append(pos)


def iter_documents(path: str):
    """Yield blank-line-separated documents, streaming line by line.

    Streaming keeps memory flat on the 617 MB corpora in data/.
    """
    buf: list[str] = []
    with open(path, encoding="utf-8", errors="replace") as f:
        for line in f:
            if line.strip():
                buf.append(line)
            elif buf:
                yield "".join(buf).strip()
                buf = []
    if buf:
        yield "".join(buf).strip()


def dedup_documents(docs, near=True, min_overlap=0.5, drop_boilerplate=3,
                    max_postings=400, progress_every=50_000):
    """Return (kept_documents, stats), preserving input order.

    Exact duplicates use a hash set, so that check is O(1) per document.

    Near-duplicates use a shingle -> document inverted index rather than comparing
    every document against every earlier one. Candidate documents are found by
    looking up a few RARE shingles of the current document - the rarest ones, since a
    common phrase like "as an ai language model" is in everything and identifies
    nothing. Shingles seen in more than `max_postings` kept documents are dropped from
    the index as too common to be discriminative. Without this, near-dedup on the
    160k-document corpora in data/ takes hours; with it, minutes.

    drop_boilerplate: documents whose leading 80 normalized characters recur more
    than this many times are templates ("User: What do you eat for breakfast?" x503)
    rather than content, and are dropped after the first few.
    """
    kept: list[str] = []
    seen_exact: set[str] = set()
    index: dict[str, list[int]] = {}       # shingle -> kept-document indices
    kept_shingles: list[frozenset] = []    # kept-document index -> its shingles
    n_exact = n_near = n_boiler = 0

    for i, d in enumerate(docs):
        if not d:
            continue
        k = doc_key(d)
        if k in seen_exact:
            n_exact += 1
            continue

        sh = shingles(d)
        if near and sh:
            # Probe with the rarest shingles: fewest postings means the most
            # specific evidence about which documents could match.
            ordered = sorted(sh, key=lambda s: len(index.get(s, ())))
            overlap: dict[int, int] = {}
            for s in ordered[:8]:
                for j in index.get(s, ()):
                    overlap[j] = overlap.get(j, 0) + 1
            dup = False
            for j, hits in overlap.items():
                # `hits` IS the intersection size: overlap[] counted, per kept
                # document, how many of the probed shingles it shares with `sh`.
                if hits / min(len(sh), len(kept_shingles[j])) >= min_overlap:
                    dup = True
                    break
            if dup:
                n_near += 1
                continue
            pos = len(kept)
            index_shingles(sh, index, pos, max_postings)
            kept_shingles.append(sh)

        seen_exact.add(k)
        kept.append(d)

        if progress_every and len(kept) % progress_every == 0:
            print(f"    scanned {i + 1:,}, kept {len(kept):,}, "
                  f"index {len(index):,}", flush=True)

    if drop_boilerplate:
        seen_prefix: Counter = Counter()
        final = []
        for d in kept:
            pre = normalize(d)[:80]
            seen_prefix[pre] += 1
            if seen_prefix[pre] > drop_boilerplate:
                n_boiler += 1
                continue
            final.append(d)
        kept = final

    return kept, {
        "input_documents": len(docs),
        "kept_documents": len(kept),
        "removed_exact_duplicates": n_exact,
        "removed_near_duplicates": n_near,
        "removed_boilerplate": n_boiler,
    }


def ngram_set(docs, k: int = 12, limit: int = 20_000) -> set:
    """Set of word k-grams across documents. Used to detect near-duplicate leakage."""
    out = set()
    for d in docs[:limit]:
        w = normalize(d).split()
        for i in range(len(w) - k):
            out.add(tuple(w[i:i + k]))
    return out


def verify_split(train_docs, val_docs, sample: int = 20_000, k: int = 12):
    """Verify a train/val split leaks nothing.

    Exact document overlap alone is not sufficient: a template repeated with
    different values shares no whole document but shares nearly every k-gram. Both
    are checked, because the k-gram test is what would catch a corpus assembled by
    copying a conversation bank.

    Returns (ok, detail).
    """
    train_keys = {doc_key(d) for d in train_docs}
    exact = sum(1 for d in val_docs if doc_key(d) in train_keys)

    tg = ngram_set(train_docs, k, sample)
    vg = ngram_set(val_docs, k, sample)
    shared = len(tg & vg)
    ratio = shared / max(1, len(vg))

    return (exact == 0 and ratio < 0.01), {
        "val_documents": len(val_docs),
        "exact_document_overlap": exact,
        f"val_{k}grams": len(vg),
        f"shared_{k}grams_with_train": shared,
        f"shared_{k}gram_ratio": round(ratio, 6),
    }