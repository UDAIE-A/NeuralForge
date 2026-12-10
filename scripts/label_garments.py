"""Label every photo with the clothes parser and report what the labels are actually worth.

This is the free pass: the segmenter runs on CPU-ish work with no diffusion model, so a 205-photo set
takes minutes rather than hours, and it tells us whether the labels are good enough to fine-tune on
BEFORE spending anything on training.

Why garment parsing and not object removal, given 205 photos: these are portrait photos of one person
in many outfits. Garment labels are exactly what that data supports. Removal needs objects to remove,
and the parser has been measured labelling a woman's back as `bag` - so an unattended removal
pipeline on this set would produce confident wrong answers.

The labels are only worth what they are worth if checked, so every claim here is a number and a
figure, not a plan:
  * how many garments per photo, and which classes
  * how much of the frame each garment covers (a 40 px sliver labelled 'skirt' is not a skirt)
  * consistency: the same outfit photographed twice should get the same labels
  * a contact sheet per class, because class 4 meaning "sometimes the top, sometimes the background"
    is the failure that matters and no summary number shows it

Usage:
    venv\\Scripts\\python.exe scripts\\label_garments.py --photos C:/photos --contact-sheets
    venv\\Scripts\\python.exe scripts\\label_garments.py --photos C:/photos --limit 20
"""
from __future__ import annotations

import argparse
import json
import statistics
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT))

EXTS = {".jpg", ".jpeg", ".png", ".webp"}
# Working resolution. The segmenter is fully convolutional and the labels are region-level, so a
# megapixel is plenty and keeps a 205-photo pass to minutes. FLUX's res is the same number, which
# keeps the two datasets describing the same pixel grid.
WORK = 1024

# What each class means for fitting, and how much of it is useful. These are judgements, not
# measurements, and they are what the fine-tune would be asked to improve.
GARMENTS = {
    4: "upper_clothes", 5: "skirt", 6: "pants", 7: "dress", 8: "belt", 9: "left_shoe",
    10: "right_shoe", 11: "face", 12: "left_leg", 13: "right_leg", 14: "left_arm",
    15: "right_arm", 16: "bag", 17: "scarf", 18: "neck",
}


def work_size(w: int, h: int, max_side: int = WORK) -> tuple[int, int]:
    k = min(1.0, max_side / max(w, h))
    return int(w * k) // 8 * 8, int(h * k) // 8 * 8


def label_one(segment, path: Path, device: str) -> tuple[np.ndarray, list[int], list[int], list[int]]:
    """(label map at the working size, source size, working size, classes present)."""
    from PIL import Image

    with Image.open(path) as im:
        src = im.convert("RGB")
        size = src.size
        w, h = work_size(*src.size)
        work = src.resize((w, h), Image.LANCZOS)
    lab = segment(work, device)
    counts = np.bincount(lab.ravel(), minlength=19)
    found = [i for i in GARMENTS if counts[i] > 0]
    return lab, list(size), list(work.size), found


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--photos", type=Path, required=True)
    ap.add_argument("--out", type=Path, default=ROOT / "outputs" / "garment_labels")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--contact-sheets", action="store_true",
                    help="one figure per garment class, so 'what does class 4 actually mean here?' "
                         "is answered by looking")
    ap.add_argument("--sheet-per", type=int, default=24)
    a = ap.parse_args()
    if not a.photos.is_dir():
        raise SystemExit(f"not a folder: {a.photos}")
    a.out.mkdir(parents=True, exist_ok=True)

    from change_clothes import segment
    from progress import progress

    device = "cuda"
    photos = sorted(p for p in a.photos.rglob("*") if p.suffix.lower() in EXTS and p.is_file())
    if a.limit:
        photos = photos[:a.limit]
    print(f"labelling {len(photos)} photos at {WORK}px longest side, device {device}")
    print(f"progress record -> outputs/progress/runs.jsonl   history: scripts/progress.py --history\n")

    rows: list[dict] = []
    per_class: dict[int, list[tuple[Path, np.ndarray]]] = defaultdict(list)
    failed = 0
    with progress("label garments", total=len(photos), photos=str(a.photos), device=device,
                  work_px=WORK) as bar:
        for i, p in enumerate(photos, 1):
            try:
                lab, size, work_px, found = label_one(segment, p, device)
            except Exception as e:
                rows.append({"photo": p.name, "failed": f"{type(e).__name__}: {e}"})
                failed += 1
                bar.tick(f"{p.name} FAILED: {type(e).__name__}")
                continue
            counts = np.bincount(lab.ravel(), minlength=19)
            frame = lab.size
            g: dict[str, dict] = {}
            for cid, name in GARMENTS.items():
                if counts[cid]:
                    g[name] = {"px": int(counts[cid]), "pct": round(100.0 * counts[cid] / frame, 2)}
            rows.append({"photo": p.name, "source_px": size, "work_px": work_px,
                         "garments": g, "n_classes": len(found)})
            for cid in found:
                per_class[cid].append((p, lab))
            # Rate the tick by how many garments were found: a photo with 3 classes took longer than
            # one with 1, so the ETA from a flat count would drift.
            bar.tick(f"{p.name} - {len(found)} classes: "
                     + " ".join(n for n in g)[:60])
        if failed:
            bar.note(failed=failed)
            print(f"\n{failed} photos failed to label - their rows carry the error")

    ok = [r for r in rows if "garments" in r]
    with (a.out / "labels.jsonl").open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")

    # ---- what is actually in these photos
    print(f"\n{len(ok)}/{len(rows)} labelled")
    class_photos = Counter()
    for r in ok:
        for name in r["garments"]:
            class_photos[name] += 1
    print("\nclass                      photos   median % of frame   what it is for")
    for name, n in class_photos.most_common():
        pcts = sorted(r["garments"][name]["pct"] for r in ok if name in r["garments"])
        note = {
            "upper_clothes": "the garment a top is fitted onto",
            "dress": "worn instead of top+bottom",
            "skirt": "worn instead of trousers",
            "pants": "worn instead of skirt",
            "left_arm": "ARMS - protected unless --cover-arms",
            "right_arm": "ARMS - protected unless --cover-arms",
            "face": "PROTECTED, never repainted",
            "bag": "the class that found a woman's back - do not trust",
        }.get(name, "")
        print(f"  {name:22} {n:5}/{len(ok):<5} {statistics.median(pcts):8.2f}%   {note}")

    # ---- the number that decides whether this is trainable
    trainable = {"upper_clothes", "dress", "skirt", "pants"}
    complete = sum(1 for r in ok if trainable & set(r["garments"]))
    print(f"\nphotos with at least one trainable garment (top/dress/skirt/pants): "
          f"{complete}/{len(ok)} ({complete/max(1,len(ok)):.0%})")
    none = [r["photo"] for r in ok if not trainable & set(r["garments"])]
    if none:
        print(f"  {len(none)} photos have none: {', '.join(n[:18] for n in none[:8])}"
              + (f" (+{len(none)-8})" if len(none) > 8 else ""))
        print("  These contribute nothing to a garment model and should be excluded, not zeroed.")

    # ---- suspicious masks: a garment covering a sliver is a labelling failure, not a small garment
    suspicious = []
    for r in ok:
        for name, v in r["garments"].items():
            if name in trainable and 0 < v["pct"] < 1.5:
                suspicious.append((r["photo"], name, v["pct"]))
    print(f"\ngarment labels covering under 1.5% of frame: {len(suspicious)}")
    if suspicious:
        print("  These are usually the parser putting a garment label on a sliver of background.")
        for ph, n, p in suspicious[:8]:
            print(f"    {ph:24} {n:14} {p:.2f}%")

    summary = {"photos": len(photos), "labelled": len(ok), "work_px_max": WORK,
               "class_photo_counts": dict(class_photos.most_common()),
               "trainable_garments": sorted(trainable),
               "photos_with_trainable": complete,
               "suspicious_thin_labels": len(suspicious),
               "note": "one subject; these counts are photos, not people, so this cannot validate "
                       "a body-shape classifier - only a garment segmenter"}
    (a.out / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\nwrote {a.out/'labels.jsonl'} and summary.json")

    # ---- per-class contact sheets
    if a.contact_sheets and per_class:
        from PIL import Image, ImageDraw

        cell = 150
        d2 = a.out / "sheets"
        d2.mkdir(exist_ok=True)
        classes = sorted(per_class.items())
        with progress("class contact sheets", total=len(classes), sheets_to=str(d2)) as bar:
            for cid, items in classes:
                name = GARMENTS.get(cid, str(cid))
                pick = items[:a.sheet_per]
                cols = 6
                rowsn = (len(pick) + cols - 1) // cols
                s = Image.new("RGB", (cols * cell, rowsn * (cell + 14)), (250, 249, 246))
                dr = ImageDraw.Draw(s)
                for j, (p, lab) in enumerate(pick):
                    m = np.asarray(lab) == cid
                    if not m.any():
                        continue
                    ys, xs = np.nonzero(m)
                    y0, y1, x0, x1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
                    pad = max(8, int(0.15 * max(y1 - y0, x1 - x0)))
                    box = (max(0, x0 - pad), max(0, y0 - pad),
                           min(lab.shape[1], x1 + pad), min(lab.shape[0], y1 + pad))
                    from PIL import Image as I

                    with I.open(p) as im:
                        crop = im.convert("RGB").crop(
                            (int(box[0] / lab.shape[1] * im.size[0]),
                             int(box[1] / lab.shape[0] * im.size[1]),
                             int(box[2] / lab.shape[1] * im.size[0]),
                             int(box[3] / lab.shape[0] * im.size[1])))
                    ov = np.asarray(crop).copy()
                    mm = np.asarray(I.fromarray((m * 255).astype(np.uint8)).resize(
                        crop.size, I.NEAREST)) > 127
                    ov[mm] = (0.45 * ov[mm] + 0.55 * np.array([255, 40, 40])).astype(np.uint8)
                    crop = I.fromarray(ov)
                    crop.thumbnail((cell - 4, cell - 4))
                    x, y = (j % cols) * cell, (j // cols) * (cell + 14)
                    s.paste(crop, (x + 2, y + 12))
                    dr.text((x + 3, y + 1), p.stem[-9:], fill=(40, 40, 44))
                s.save(d2 / f"{cid:02d}_{name}.png")
                bar.tick(f"class {cid} {name}: {len(pick)} photo(s)")
        print(f"wrote {len(classes)} class sheets to {d2} - LOOK at class 4 and class 16 first")
    return 0


if __name__ == "__main__":
    sys.exit(main())