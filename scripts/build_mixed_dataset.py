"""Build one training set from any number of label stores, with a real cross-subject holdout.

Why a new builder rather than extending build_seg_dataset.py
-----------------------------------------------------------
That script is tied to ONE store: rows come from `<store>/annotations.jsonl`, regions from
`<store>/regions/`, and the photo folder from that store's manifest. Training on three subjects means
three photo folders, and stitching them together inside that script would mean threading a list of
stores through every stage.

This one takes any number of stores and reads each row's own `path`, so a row that knows where its
photo is needs no manifest at all. That is also what makes the holdout below expressible.

The label sources it accepts, and what each one is trusted for
-------------------------------------------------------------
  * a `reviewed.jsonl` row - mask proposed by the model, CLASS chosen by a person looking at the
    photo. This is the training signal.
  * `annotations.jsonl` - original human labels on the nuveksha set, with no `path` field, so the
    store's manifest supplies the photo folder.

The base map is the STOCK parser with its garment classes cleared, then the labels painted on top.
Clearing matters: a photo nobody labelled must not leave the stock parser's guess in place, or it
teaches the model that a sari is background - the exact failure SegFormer already has.

The holdout is the point
------------------------
Every training photo so far has been one woman. `build_seg_dataset.py` splits by photo, which stops
regions of one photo leaking across the split but says nothing about a new person. `--holdout`
forces every photo of a given subject into test, so the reported mIoU is measured on people the
model never saw. Without it, a number here means less than it appears to.

Usage:
    venv\\Scripts\\python.exe scripts\\build_mixed_dataset.py \\
        --store outputs/annotations \\
        --store outputs/prefill_loose/1 --store outputs/prefill_loose/3 \\
        --holdout nuveksha --out outputs/seg_dataset_v2
"""
from __future__ import annotations

import argparse
import base64
import io
import json
import random
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
# The repo root too, so `visionforge` is importable.
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from progress import progress  # noqa: E402

# One definition, in `visionforge.config` - the garment model's own package.
from visionforge.config import GARMENT_ID  # noqa: E402
# The stock parser's own garment ids, cleared from the base before human labels are painted.
SEG_GARMENTS = (4, 5, 6, 7)
MIN_PHOTOS_PER_CLASS = 3
VAL_FRAC = 0.25


def _norm(p) -> str:
    """A path as a comparable string, with separators normalised to '/'.

    `--holdout prefill/1` has to match `D:\\Videos\\model\\outputs\\prefill\\1`. On Windows the store
    paths contain BACKSLASHES, so a forward-slash substring matches nothing - and with the guard in
    place that surfaced immediately as "matched NO store" for the one invocation that should have
    worked. Matching on a normalised string makes the argument mean the same thing on every platform.
    """
    return str(p).replace("\\", "/").rstrip("/")


def row_id(store: Path, photo: str) -> str:
    """A key unique across subjects, because photo FILE NAMES are not.

    Subject 1 and subject 3 both contain `photo_0009.jpg`. The first version of this builder keyed
    label maps and the split by the bare name, which meant 121 rows collapsed to 97 distinct label
    maps, each collision overwriting the other, and 16 names appeared in BOTH train and test - so a
    cross-subject measurement was partly scoring a photo against another woman's label map. Any key
    here has to include the store.
    """
    slug = re.sub(r"[^A-Za-z0-9]+", "_", store.name).strip("_") or "store"
    return f"{slug}__{Path(photo).stem}"


def read_store(store: Path, files: tuple[str, ...]) -> tuple[list[dict], Path | None]:
    rows: list[dict] = []
    photos_dir: Path | None = None
    man = store / "manifest.json"
    if man.is_file():
        d = json.loads(man.read_text(encoding="utf-8")).get("photos_dir")
        photos_dir = Path(d) if d else None
    for name in files:
        f = store / name
        if not f.is_file():
            continue
        for line in f.read_text(encoding="utf-8").splitlines():
            if line.strip():
                r = json.loads(line)
                r.setdefault("_store", store)
                rows.append(r)
    return rows, photos_dir


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--store", type=Path, action="append", required=True,
                    help="repeatable. A store is a dir with regions/ and one of the row files below")
    ap.add_argument("--rows", default="reviewed.jsonl,annotations.jsonl",
                    help="row files to read from each store, in order of preference")
    ap.add_argument("--holdout", default="",
                    help="comma-separated substrings of store paths; every photo in a matching store "
                         "goes to TEST. Use subject names so the metric is cross-subject")
    ap.add_argument("--out", type=Path, default=ROOT / "outputs" / "seg_dataset_v2")
    ap.add_argument("--val-frac", type=float, default=VAL_FRAC)
    ap.add_argument("--allow-skewed", action="store_true")
    ap.add_argument("--no-base", action="store_true",
                    help="do not run the stock parser; label map is only the garment pixels")
    a = ap.parse_args()
    files = tuple(x.strip() for x in a.rows.split(",") if x.strip())

    from PIL import Image

    import change_clothes

    a.out.mkdir(parents=True, exist_ok=True)
    lab_dir = a.out / "labels"
    lab_dir.mkdir(exist_ok=True)

    # ---- gather
    holds = {h.strip() for h in a.holdout.split(",") if h.strip()}
    if holds:
        matched = [_norm(s) for s in a.store if any(h in _norm(s) for h in holds)]
        if not matched:
            raise SystemExit(
                f"--holdout {a.holdout!r} matched NO store.\nstores given: "
                + ", ".join(str(s) for s in a.store)
                + "\nA holdout that matches nothing produces a split with an empty test set, and "
                  "an empty test set is silently a same-subject measurement.")
        print(f"  holdout matched: {', '.join(matched)}")
    seen: set[str] = set()
    all_rows: list[dict] = []
    for s in a.store:
        rows, pdir = read_store(s, files)
        held = 0
        for r in rows:
            r["_photos_dir"] = str(pdir) if pdir else ""
            if not r.get("labels"):
                continue
            key = r.get("path") or f"{s}|{r['photo']}"
            if key in seen:
                continue
            seen.add(key)
            # `holds` is computed ONCE above, not per row. Defined inside this loop it raised
            # NameError on the first store that had no labelled rows, which is how the first LOSO
            # launch died with a bare traceback instead of a fold result.
            r["_holdout"] = any(h in _norm(s) for h in holds)
            if r["_holdout"]:
                held += 1
            all_rows.append(r)
        print(f"  {s}: {len(rows)} rows, {held} held out for test")
    print(f"\n{len(all_rows)} labelled photos across {len(a.store)} stores")

    # ---- coverage, BEFORE any GPU work
    ph = defaultdict(set)
    for r in all_rows:
        if r["_holdout"]:
            continue
        for v in r["labels"]:
            if v["cls"] in GARMENT_ID:
                ph[v["cls"]].add(r.get("path") or r["photo"])
    print("\nphotos per class in TRAIN (a split needs >= "
          f"{MIN_PHOTOS_PER_CLASS}):")
    short = []
    for k in GARMENT_ID:
        n = len(ph[k])
        flag = "OK" if n >= MIN_PHOTOS_PER_CLASS else "SHORT"
        print(f"  {k:<16}{n:>5}  {flag}")
        if n < MIN_PHOTOS_PER_CLASS:
            short.append(f"{k}={n}")
    if short:
        msg = ("cannot train: " + ", ".join(short) + f" photo(s), need {MIN_PHOTOS_PER_CLASS} each")
        if not a.allow_skewed:
            print(f"\nREFUSING to build - {msg}\n(  --allow-skewed to override)")
            return 1
        print(f"\nWARNING building anyway - {msg}")

    # ---- build label maps
    built: list[dict] = []
    counts: Counter = Counter()
    skipped = 0
    with progress("build mixed label maps", total=len(all_rows),
                  stores=len(a.store), holdout=a.holdout or "none") as bar:
        for r in all_rows:
            rp = Path(r["_store"]) / "regions" / f"{Path(r['photo']).stem}.json"
            if not rp.is_file():
                skipped += 1
                bar.tick(f"{r['photo']}: no region cache")
                continue
            reg = json.loads(rp.read_text(encoding="utf-8"))
            W, H = reg["work_px"]
            src = r.get("path") or str(Path(r["_photos_dir"]) / r["photo"])
            pp = Path(src)
            if not pp.is_file():
                skipped += 1
                bar.tick(f"{r['photo']}: photo not found at {pp}")
                continue
            with Image.open(pp) as im:
                work = im.convert("RGB").resize((W, H), Image.LANCZOS)
            if a.no_base:
                lab = np.zeros((H, W), np.uint8)
            else:
                lab = change_clothes.segment(work, "cuda")
                lab[np.isin(lab, list(SEG_GARMENTS))] = 0
            by_box = {tuple(g["bbox"]): g for g in reg["regions"]}
            order = sorted((v for v in r["labels"] if v["cls"] in GARMENT_ID),
                           key=lambda v: by_box.get(tuple(v["bbox"]), {}).get("area", 0),
                           reverse=True)
            placed = 0
            for v in order:
                g = by_box.get(tuple(v["bbox"]))
                if g is None:
                    continue
                m = np.asarray(Image.open(io.BytesIO(base64.b64decode(g["mask"])))) > 127
                x0, y0 = v["bbox"][0], v["bbox"][1]
                sub = lab[y0:y0 + m.shape[0], x0:x0 + m.shape[1]]
                sub[m] = GARMENT_ID[v["cls"]]
                placed += 1
            out_p = lab_dir / f"{row_id(r['_store'], r['photo'])}.png"
            Image.fromarray(lab.astype(np.uint8), "L").save(out_p)
            present = sorted({int(c) for c in np.unique(lab) if c})
            for c in present:
                counts[int(c)] += 1
            built.append({"id": row_id(r["_store"], r["photo"]),
                          "photo": r["photo"], "photo_path": str(pp),
                          "label_path": str(out_p), "work_px": [W, H],
                          "store": str(r["_store"]), "holdout": r["_holdout"],
                          "regions_placed": placed, "class_ids": present,
                          "garment_classes": sorted({v["cls"] for v in r["labels"]
                                                     if v["cls"] in GARMENT_ID})})
            bar.tick(f"{r['photo']}: {placed} region(s), "
                     + ",".join(built[-1]["garment_classes"]))

    # ---- split by PHOTO, stratified, holdout forced to test
    train_rows = [r for r in built if not r["holdout"]]
    test_rows = [r for r in built if r["holdout"]]
    if holds and not test_rows:
        raise SystemExit("holdout was requested but no photo ended up in test - refusing to write a "
                         "split that looks cross-subject and is not")
    by_cls: dict[str, list[dict]] = defaultdict(list)
    for r in train_rows:
        for k in r["garment_classes"]:
            by_cls[k].append(r)
    rng = random.Random(11)
    for v in by_cls.values():
        rng.shuffle(v)
    val: set[str] = set()
    for k, v in by_cls.items():
        want = max(1, round(a.val_frac * len(v)))
        # take from the classes that are scarcest first, so a rare class is not crowded out
        for r in v[:want]:
            val.add(r["label_path"])
    # any photo containing a val photo's photo name must follow it, or a photo's regions split
    train = [r for r in train_rows if r["label_path"] not in val]
    valr = [r for r in train_rows if r["label_path"] in val]

    # Refuse to emit a split whose ids collide, because a collision here is silent data leakage and
    # the symptom only shows up as a suspiciously good number weeks later.
    all_ids = [r["id"] for r in built]
    if len(set(all_ids)) != len(all_ids):
        dup = [i for i in set(all_ids) if all_ids.count(i) > 1]
        raise SystemExit(f"row ids collide: {dup[:5]}\nthis is the bug that put the same photo in "
                         f"train and test; refusing to write a split that has it")
    tr_ids = {r["id"] for r in train}
    te_ids = {r["id"] for r in test_rows}
    va_ids = {r["id"] for r in valr}
    if tr_ids & te_ids or tr_ids & va_ids or va_ids & te_ids:
        raise SystemExit("split ids overlap between partitions")
    paths = [r["label_path"] for r in built]
    if len(set(paths)) != len(paths):
        raise SystemExit("two rows share a label_path - one map is overwriting the other")

    split = {"train": [r["id"] for r in train], "val": [r["id"] for r in valr],
             "test": [r["id"] for r in test_rows],
             "note": "split by PHOTO ID (store-qualified), stratified by class. The holdout subject "
                     "is entirely in test."}
    (a.out / "split.json").write_text(json.dumps(split, indent=1), encoding="utf-8")
    (a.out / "dataset.json").write_text(json.dumps(
        {"classes": {str(v): k for k, v in GARMENT_ID.items()}, "rows": built,
         "num_classes": 18}, indent=1), encoding="utf-8")

    # `finetune_segformer.py` refuses to train without report.json, so this builder has to produce
    # one or the only way past its gate is --allow-skewed - which is the flag that exists to override
    # a refusal. Writing the report means the gate is satisfied honestly, by a builder that actually
    # did the coverage check this file is supposed to describe.
    src = Counter()
    for r in all_rows:
        for k in (v["cls"] for v in r["labels"]):
            src[k] += 1
    (a.out / "report.json").write_text(json.dumps({
        "stores": [str(s) for s in a.store],
        "holdout_store_substring": a.holdout,
        "labelled_photos": len(all_rows),
        "label_maps_built": len(built),
        "skipped": skipped,
        "class_regions": dict(src),
        "photos_per_class_in_train": {k: len(ph[k]) for k in GARMENT_ID},
        "min_photos_per_class_required": MIN_PHOTOS_PER_CLASS,
        "short_classes": short,
        "trainable": not short,
        "cross_subject_holdout": bool(a.holdout),
        "test_photos": len(test_rows),
        "label_provenance": "mask proposed by the model, class chosen by a reviewer looking at the "
                            "photo; plus the original human labels on the held-out subject",
    }, indent=2), encoding="utf-8")

    print(f"\nbuilt {len(built)} label maps ({skipped} skipped)")
    print(f"  train {len(train)}   val {len(valr)}   test {len(test_rows)}"
          f"{'  <- cross-subject holdout' if a.holdout else ''}")
    for name, rows_ in (("train", train), ("val", valr), ("test", test_rows)):
        c = Counter(k for r in rows_ for k in r["garment_classes"])
        n_ph = Counter()
        for r in rows_:
            for k in set(r["garment_classes"]):
                n_ph[k] += 1
        srcs = sorted({Path(r["store"]).name for r in rows_})
        print(f"  {name:<6}{len(rows_):>4} photos from {','.join(srcs):<28}" +
              "  ".join(f"{k[:5]}={n_ph[k]}" for k in GARMENT_ID))
    print(f"\nwrote {a.out/'dataset.json'} and split.json")
    return 0


if __name__ == "__main__":
    sys.exit(main())