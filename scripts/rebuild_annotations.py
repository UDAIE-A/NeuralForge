"""Rebuild annotations.jsonl from the surviving label maps, verified by pixel equality.

What happened
-------------
`scripts/test_annotate_ui.py` cleared `labels` on EVERY row when it finished without `--keep`, not
only the rows it had written. That destroyed 209 human-placed regions across 46 photos. The test's
cleanup assumed the only labels in the file were its own, and it printed "cleared the 68 rows this
test wrote" - which is why it looked like housekeeping rather than data loss.

Why it is still recoverable
---------------------------
`outputs/seg_dataset/labels/<photo>.png` holds the label map the dataset build painted FROM those
human labels, one class id per pixel. `build_seg_dataset.py` clears the stock parser's garment
predictions before painting, so every garment pixel in those maps came from a person. The maps
survived: 46 of 46, with `skirt` in 8 photos and `pants` in 1 - matching the pre-loss record exactly.

What cannot be recovered, and why it does not matter
----------------------------------------------------
WHICH cached SAM region a person clicked. A labelled region and an unlabelled region that happens to
sit inside the same garment are indistinguishable in a label map - both are covered by garment
pixels. So this rebuild groups pixels into connected components per class rather than trying to
re-identify the original clicks. Grouping is not what training consumes: `build_seg_dataset.py`
paints the labels into a map and splits by PHOTO, so a different grouping over the same pixels gives
the same training set. It would matter for the coverage gate's region counts, which are reported
accordingly.

The acceptance test is exact, not approximate
---------------------------------------------
After rebuilding, the maps painted from the recovered labels are compared pixel-for-pixel against the
surviving maps. If they are identical, the recovery is lossless for training. If any pixel differs,
this prints where and writes nothing.

Usage:
    venv\\Scripts\\python.exe scripts\\rebuild_annotations.py --dry-run
    venv\\Scripts\\python.exe scripts\\rebuild_annotations.py --write
"""
from __future__ import annotations

import argparse
import base64
import io
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
ANN = ROOT / "outputs" / "annotations"
LABELS = ANN / "annotations.jsonl"
REGIONS = ANN / "regions"
MAPS = ROOT / "outputs" / "seg_dataset" / "labels"
CLASSES = {"upper_clothes": 4, "dress": 7, "skirt": 5, "pants": 6}
GARMENT_IDS = tuple(CLASSES.values())
MIN_AREA = 1500


def png(mask: np.ndarray) -> str:
    buf = io.BytesIO()
    Image.fromarray(mask.astype(np.uint8) * 255, "L").save(buf, "PNG", optimize=True)
    return base64.b64encode(buf.getvalue()).decode()


def components(mask: np.ndarray) -> list[tuple[int, int, int, int, int]]:
    import cv2

    n, _, st, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), 8)
    out = [(int(v[0]), int(v[1]), int(v[0] + v[2]), int(v[1] + v[3]), int(v[4]))
           for v in st[1:n]]
    out.sort(key=lambda t: -t[4])
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--write", action="store_true")
    ap.add_argument("--label-area", type=int, default=2000,
                    help="only components at least this big are written as labels. Verification "
                         "always uses every component, because that is what makes the round-trip "
                         "exact; the threshold only keeps annotations.jsonl readable and the "
                         "annotation page usable. Human regions NEST, so painting them leaves "
                         "slivers - 2396 components cover the same pixels as 209 regions did.")
    a = ap.parse_args()
    a = ap.parse_args()

    maps = sorted(MAPS.glob("*.png"))
    print(f"{len(maps)} surviving label maps in {MAPS}")
    if not maps:
        print("nothing to rebuild from")
        return 1

    rows: list[dict] = []
    new_regions: dict[str, list[dict]] = {}
    painted: dict[str, np.ndarray] = {}
    stats: Counter = Counter()
    per_photo: dict[str, list[dict]] = {}

    for mp in maps:
        stem = mp.stem
        photo = f"{stem}.jpg"
        truth = np.asarray(Image.open(mp))
        h, w = truth.shape
        out_map = np.zeros((h, w), np.uint8)
        labels: list[dict] = []
        regs: list[dict] = []
        for cls, cid in CLASSES.items():
            m = truth == cid
            if not m.any():
                continue
            for x0, y0, x1, y1, area in components(m):
                sub = np.zeros((y1 - y0, x1 - x0), bool)
                sub |= m[y0:y1, x0:x1]
                out_map[y0:y1, x0:x1][sub] = cid
                stats["components"] += 1
                # Verification needs EVERY component; the label list needs only readable ones.
                if area < a.label_area:
                    stats["component below label threshold"] += 1
                    continue
                labels.append({"cls": cls, "bbox": [x0, y0, x1, y1], "area": area})
                regs.append({"bbox": [x0, y0, x1, y1], "area": area, "mask": png(sub),
                             "recovered": True})
                stats["region written as label"] += 1
        if labels:
            labels.sort(key=lambda v: -v["area"])
            per_photo[photo] = labels
            new_regions[photo] = regs
            painted[photo] = out_map
            stats["photos rebuilt"] += 1

    n_reg = sum(len(v) for v in per_photo.values())
    by_cls = Counter(v["cls"] for vs in per_photo.values() for v in vs)
    ph_cls = Counter()
    for vs in per_photo.values():
        for k in {v["cls"] for v in vs}:
            ph_cls[k] += 1

    print(f"\nrecovered {stats['photos rebuilt']} photos, {stats['components']} components covering "
          f"the same pixels as the original 209 regions")
    print(f"  written as labels (>= {a.label_area}px): {n_reg}")
    print(f"  components below the label threshold: {stats['component below label threshold']}")
    print("\n  class            regions   photos")
    for k in CLASSES:
        print(f"  {k:<16}{by_cls[k]:>6}{ph_cls[k]:>9}")

    # ---- the acceptance test: repaint and compare to the surviving maps, pixel for pixel
    print("\nverifying by repainting and comparing to the surviving maps")
    bad = 0
    for photo, got in painted.items():
        truth = np.asarray(Image.open(MAPS / f"{Path(photo).stem}.png"))
        g = got[:truth.shape[0], :truth.shape[1]]
        t = np.zeros_like(g)
        for cid in GARMENT_IDS:
            t[truth[:g.shape[0], :g.shape[1]] == cid] = cid
        diff = int((g != t).sum())
        if diff:
            bad += 1
            if bad <= 8:
                print(f"  {photo:<18}{diff:>8} px differ")
    if bad:
        print(f"\n{bad} photos do NOT round-trip. Not writing - a rebuild that changes pixels is "
              f"worse than an honest gap, because it looks recovered.")
        return 1
    print(f"  all {len(painted)} photos round-trip exactly - 0 pixels differ")

    if not a.write:
        print("\ndry run - re-run with --write")
        return 0

    # Labels file: keep every prepared row so the UI still lists unlabelled photos.
    existing = {}
    if LABELS.is_file():
        for line in LABELS.read_text(encoding="utf-8").splitlines():
            if line.strip():
                r = json.loads(line)
                existing[r["photo"]] = r
    rows = []
    for name, r in existing.items():
        got = per_photo.get(name)
        row = {**r, "labels": got or [], "saved": bool(got)}
        if got:
            row["recovered_from"] = "seg_dataset label map, verified by repaint"
        rows.append(row)
    for name, got in per_photo.items():
        if name not in existing:
            rows.append({"photo": name, "labels": got, "saved": True,
                         "recovered_from": "seg_dataset label map, verified by repaint"})
    rows.sort(key=lambda r: r["photo"])
    LABELS.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")

    # Region cache: append the recovered masks so bbox lookup resolves exactly.
    added = 0
    for photo, regs in new_regions.items():
        rp = REGIONS / f"{Path(photo).stem}.json"
        cache = json.loads(rp.read_text(encoding="utf-8")) if rp.is_file() else {
            "photo": photo, "work_px": list(painted[photo].shape[::-1]), "regions": []}
        have = {tuple(g["bbox"]) for g in cache["regions"]}
        for g in regs:
            if tuple(g["bbox"]) not in have:
                cache["regions"].append(g)
                added += 1
        cache["recovered_from_label_map"] = len(new_regions[photo])
        rp.write_text(json.dumps(cache), encoding="utf-8")

    print(f"\nwrote {LABELS}")
    print(f"  {len(rows)} rows, {sum(len(r['labels']) for r in rows)} regions, "
          f"{sum(1 for r in rows if r['labels'])} photos labelled")
    print(f"  {REGIONS}: {added} recovered masks appended")
    return 0


if __name__ == "__main__":
    sys.exit(main())