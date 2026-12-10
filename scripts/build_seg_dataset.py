"""Turn the human annotations into a training set, and refuse to build one that cannot work.

The refusal is the important part. A fine-tune on a skewed set does not fail loudly - it produces a
model that predicts the dominant class confidently and calls it success. Measured on what has been
labelled so far:

    dress  61 (82%)   upper_clothes  11 (15%)   skirt  2 (3%)   pants  0 (0%)

A model trained on that learns "everything is a dress". So the dataset builder checks coverage before
writing anything, reports exactly what is missing, and by default stops rather than handing over a
dataset that will waste an evening.

It also merges SegFormer's OTHER classes. face, arms, legs, hair, belt, shoes, bag and background were
measured reliable on this wardrobe even where its garment classes were not, and a segmenter needs
negative examples for them or it will paint a face with class 4. The four human-labelled garment
classes are overwritten; everything else keeps what SegFormer said.

Usage:
    venv\\Scripts\\python.exe scripts\\build_seg_dataset.py
    venv\\Scripts\\python.exe scripts\\build_seg_dataset.py --allow-skewed          # build anyway
    venv\\Scripts\\python.exe scripts\\build_seg_dataset.py --min-per-class 3
    venv\\Scripts\\python.exe scripts\\build_seg_dataset.py --drop-classes pants,skirt

Output, under outputs/seg_dataset:
    dataset.json          one row per photo: label-map path, photo path, classes present
    labels/<stem>.png     uint8 label maps, in change_clothes.LABELS encoding
    split.json            train/val/test by PHOTO, never by region - regions from one photo share
                          lighting, background and pose, so splitting by region leaks the val set
                          into training and reports an accuracy that means nothing
    report.json           class counts, coverage, and the verdict
"""
from __future__ import annotations

import argparse
import base64
import io
import json
import random
import sys
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
from progress import progress  # noqa: E402

# The four classes a person placed. Same integer encoding as change_clothes.LABELS.
GARMENT_ID = {"upper_clothes": 4, "dress": 7, "skirt": 5, "pants": 6}
# Everything else SegFormer gets to keep, because its body classes measured reliable on this set
# (on_person 1.00 for face, arms and legs across all 205 photos) while its garment classes did not.
#
# 0..17 exactly. There is NO neck class: this checkpoint's id2label stops at 17 "Scarf". `neck` in
# change_clothes is SKIN=18, which belongs to refine_masks' own label set - a different mask source
# that SegFormer never emits. Listing it here inflated the class count to 19 and made the trainer
# reinitialise the classifier head for a class that can never appear.
KEEP = {0: "background", 1: "hat", 2: "hair", 3: "sunglasses", 8: "belt", 9: "left_shoe",
        10: "right_shoe", 11: "face", 12: "left_leg", 13: "right_leg", 14: "left_arm",
        15: "right_arm", 16: "bag", 17: "scarf"}
# SegFormer's garment classes are overwritten unconditionally - they are the ones being replaced.
SEG_GARMENTS = {4, 5, 6, 7}
NUM_CLASSES = 18
VAL_FRAC, TEST_FRAC = 0.25, 0.15


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--annotations", type=Path, default=ROOT / "outputs" / "annotations")
    ap.add_argument("--out", type=Path, default=ROOT / "outputs" / "seg_dataset")
    ap.add_argument("--photos", type=Path, default=None)
    ap.add_argument("--min-per-class", type=int, default=3,
                    help="photos needed per garment class before a fine-tune is worth running")
    ap.add_argument("--drop-classes", default="",
                    help="garment classes to exclude from the label space entirely")
    ap.add_argument("--allow-skewed", action="store_true",
                    help="build the dataset even though the class coverage cannot train a segmenter")
    ap.add_argument("--seed", type=int, default=7)
    a = ap.parse_args()

    lf = a.annotations / "annotations.jsonl"
    rd = a.annotations / "regions"
    if not lf.is_file():
        print(f"missing {lf}\nrun the annotation tool first")
        return 1
    man = a.annotations / "manifest.json"
    pdir = a.photos or (Path(json.loads(man.read_text(encoding="utf-8"))["photos_dir"])
                        if man.is_file() else None)
    if pdir is None or not pdir.is_dir():
        print("no photo folder - pass --photos")
        return 1

    rows = [json.loads(l) for l in lf.read_text(encoding="utf-8").splitlines() if l.strip()]
    drop = {c.strip() for c in a.drop_classes.split(",") if c.strip()}
    classes = [c for c in GARMENT_ID if c not in drop]
    if not classes:
        raise SystemExit("every garment class was dropped; there is nothing to train")

    from PIL import Image

    from change_clothes import segment

    lab_dir = a.out / "labels"
    lab_dir.mkdir(parents=True, exist_ok=True)

    built: list[dict] = []
    counts: Counter = Counter()
    NAMES = {**KEEP, **{v: k for k, v in GARMENT_ID.items()}}
    skipped_unlabelled = 0
    print(f"photos {pdir}")
    print(f"classes {classes}")
    print(f"progress -> outputs/progress/runs.jsonl\n")

    with progress("build label maps", total=len(rows)) as bar:
        for r in rows:
            labs = r.get("labels") or []
            rp = rd / f"{Path(r['photo']).stem}.json"
            pp = pdir / r["photo"]
            if not labs:
                # A photo nobody labelled must NOT become a training example. Its garment classes are
                # cleared below and nothing puts them back, so it would teach the model that a sari is
                # background - the exact failure SegFormer already has. This bit 56 phantom photos the
                # first time it ran: 48 label maps built from 12 labelled ones.
                bar.tick(f"{r['photo']}: no human labels, EXCLUDED from the dataset")
                skipped_unlabelled += 1
                continue
            if not rp.is_file() or not pp.is_file():
                bar.tick(f"{r['photo']}: missing regions or photo")
                continue
            reg = json.loads(rp.read_text(encoding="utf-8"))
            W, H = reg["work_px"]
            with Image.open(pp) as im:
                work = im.convert("RGB").resize((W, H), Image.LANCZOS)
            base = segment(work, "cuda")
            # SegFormer's garment classes are cleared first, so nothing of class 4/5/6/7 survives.
            # SegFormer's garment classes are cleared first, so nothing of class 4/5/6/7 survives.
            lab = base.copy()
            lab[np.isin(lab, list(SEG_GARMENTS))] = 0
            by_box = {tuple(g["bbox"]): g for g in reg["regions"]}
            placed = 0
            # Largest region first: SAM regions nest, so painting in the order the regions came out
            # lets a small garment be swallowed by a big one that overlaps it.
            order = sorted((v for v in labs if v["cls"] in classes),
                           key=lambda v: by_box.get(tuple(v["bbox"]), {}).get("area", 0),
                           reverse=True)
            for v in order:
                g = by_box.get(tuple(v["bbox"]))
                if g is None:
                    continue
                m = np.asarray(Image.open(io.BytesIO(base64.b64decode(g["mask"])))) > 127
                x0, y0 = v["bbox"][0], v["bbox"][1]
                sub = lab[y0:y0 + m.shape[0], x0:x0 + m.shape[1]]
                sub[m] = GARMENT_ID[v["cls"]]
                placed += 1
            stem = Path(r["photo"]).stem
            out_p = lab_dir / f"{stem}.png"
            Image.fromarray(lab.astype(np.uint8), "L").save(out_p)
            present = sorted({int(c) for c in np.unique(lab) if c})
            for c in present:
                counts[int(c)] += 1
            built.append({"photo": r["photo"], "photo_path": str(pp),
                          "label_path": str(out_p), "work_px": [W, H],
                          "regions_placed": placed, "class_ids": present,
                          "class_names": sorted({NAMES.get(c, str(c)) for c in present})})
            bar.tick(f"{r['photo']}: {placed} human region(s), classes "
                     + ",".join(str(c) for c in present))

    # ---- coverage, and the refusal
    photos_per_class = {c: counts.get(GARMENT_ID[c], 0) for c in classes}
    missing = {c: n for c, n in photos_per_class.items() if n < a.min_per_class}
    total_garment = sum(counts.get(GARMENT_ID[c], 0) for c in classes)
    dist = {c: (counts.get(GARMENT_ID[c], 0) / max(1, total_garment)) for c in classes}
    skew = max(dist.values()) if dist else 1.0

    verdict = "CAN TRAIN"
    reasons: list[str] = []
    if not built:
        verdict, _ = "NOTHING ANNOTATED", ["no photo had labels"]
    elif missing:
        verdict = "CANNOT TRAIN - COVERAGE"
        reasons.append(f"photos per class: {photos_per_class}, need {a.min_per_class} each")
        reasons.append(f"missing or too few: {', '.join(f'{k} ({v})' for k, v in missing.items())}")
    elif skew > 0.6:
        verdict = "CAN TRAIN BUT SKEWED"
        reasons.append(f"the dominant class is {skew:.0%} of garment photos; the model will "
                       f"predict it and little else")

    print(f"\n{len(built)} label maps written to {lab_dir}")
    if skipped_unlabelled:
        print(f"{skipped_unlabelled} photos had no human labels and were EXCLUDED - an unlabelled "
              f"photo would clear its garment classes and teach that a garment is background")
    print(f"\nphotos per garment class (need {a.min_per_class} each):")
    for c in classes:
        n = photos_per_class[c]
        flag = "  <-- none" if n == 0 else ("  <-- thin" if n < a.min_per_class else "")
        print(f"  {c:<16}{n:>4}{flag}")
    print(f"\nshare of garment photos: "
          + "  ".join(f"{c} {dist[c]:.0%}" for c in classes))
    print(f"\nVERDICT: {verdict}")
    for r in reasons:
        print(f"  - {r}")

    if verdict.startswith("CANNOT") and not a.allow_skewed:
        print("\nRefusing to write the split, because training on this would produce a model that")
        print("predicts the dominant class and reports a good-looking loss. Nothing is lost by")
        print(f"waiting: label {sum(missing.values())} more photo(s), weighted to "
              f"{', '.join(missing)}.")
        print("Pass --allow-skewed to build it anyway.")
        (a.out / "report.json").write_text(json.dumps(
            {"built": len(built), "photos_per_class": photos_per_class,
             "class_share": dist, "verdict": verdict, "reasons": reasons,
             "built_despite": a.allow_skewed}, indent=2), encoding="utf-8")
        print(f"wrote {a.out/'report.json'}")
        return 2
    # ---- split by PHOTO, stratified by class.
    #
    # By photo, because splitting by region leaks: regions from one photo share the lighting, the
    # background and the pose, so a val region of photo N is predicted by a model that already saw
    # three other regions of photo N.
    #
    # Stratified, because the random split produced ZERO `pants` photos in validation. The metric
    # then printed IoU 0.000 with support 0, which reads as "the model cannot do pants" when it
    # means "there were no pants in the test set". A class you cannot measure is a class you have
    # not fixed - and pants is the class this whole exercise exists for.
    rng = random.Random(a.seed)
    wanted_ids = {GARMENT_ID[c] for c in classes}
    id2name = {v: k for k, v in GARMENT_ID.items()}
    photo_classes = {r["photo"]: {int(c) for c in r["class_ids"] if int(c) in wanted_ids}
                     for r in built}

    n = len(built)
    n_val = max(1, round(n * VAL_FRAC))
    n_test = max(1, round(n * TEST_FRAC))

    val: list[str] = []
    test: list[str] = []
    train: list[str] = []
    for cname in classes:
        cid = GARMENT_ID[cname]
        h = sorted(p for p, cs in photo_classes.items() if cid in cs)
        rng.shuffle(h)
        # one for val so it is measurable, one for test, one for train if photos allow
        if len(h) >= 1:
            val.append(h[0])
        if len(h) >= 2:
            test.append(h[1])
        if len(h) >= 3:
            train.append(h[2])

    taken = set(val) | set(test) | set(train)
    rest = sorted(p for p in photo_classes if p not in taken)
    rng.shuffle(rest)
    want_train = max(1, n - n_val - n_test)
    while len(train) < want_train and rest:
        train.append(rest.pop())
    while len(val) < n_val and rest:
        val.append(rest.pop())
    while len(test) < n_test and rest:
        test.append(rest.pop())
    while rest:                      # nothing is dropped; overflow goes to the largest part
        (train if len(train) <= len(val) else val).append(rest.pop())

    split = {"train": sorted(set(train)), "val": sorted(set(val)), "test": sorted(set(test))}

    print("\nsplit (by photo, stratified by class): "
          + "  ".join(f"{k}={len(v)}" for k, v in split.items()))
    for k, v in split.items():
        have: Counter = Counter()
        for p in v:
            for c in photo_classes.get(p, ()):
                have[id2name[c]] += 1
        print(f"  {k:<6}" + "  ".join(f"{c}={have.get(c, 0)}" for c in classes))
    blind = [c for c in classes
             if not any(GARMENT_ID[c] in photo_classes.get(p, ()) for p in split["val"])]
    if blind:
        print(f"  WARNING: no validation photo contains {', '.join(blind)} - those classes cannot "
              f"be measured until more are labelled. A class you cannot measure is not a class you "
              f"have fixed.")

    (a.out / "dataset.json").write_text(json.dumps(
        {"root": str(a.out), "photos_dir": str(pdir), "work_px_note": "labels are at the working "
         "resolution the annotation tool used (1024px longest side)",
         "classes": {**{v: k for k, v in GARMENT_ID.items()}, **KEEP},
         "rows": built}, indent=2), encoding="utf-8")
    (a.out / "split.json").write_text(json.dumps(split, indent=2), encoding="utf-8")
    (a.out / "report.json").write_text(json.dumps(
        {"built": len(built), "photos_per_class": photos_per_class, "class_share": dist,
         "verdict": verdict, "reasons": reasons, "split_sizes":
             {k: len(v) for k, v in split.items()},
         "seed": a.seed, "note": "split is by photo, never by region"}, indent=2),
        encoding="utf-8")
    print(f"\nwrote dataset.json ({len(built)} rows), split.json "
          + ", ".join(f"{k}={len(v)}" for k, v in split.items()) + ", report.json")
    return 0


if __name__ == "__main__":
    sys.exit(main())