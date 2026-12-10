"""Label photos at scale by REVIEW, then train on the reviewed labels.

Why this exists
---------------
Two facts set the ceiling on naming, and both are now settled by measurement rather than opinion:

  * The model finds garments well - mask IoU 0.910 against 46 human labels. So masks do not need
    human drawing.
  * The model names them badly - garment mIoU 0.347, `skirt` never above ~0.01 - and pseudo-labelling
    cannot fix that, because the model naming its own regions reproduces its own errors.
  * An independent label source was tried and rejected on measurement: `garment_geometry.py` found
    Sapiens' `Lower_Clothing` absent on 8 of 8 sampled photos and its `Upper_Clothing` swallowing
    whole saris.

So the names must come from someone who can look at a photo. That is what this script supports: it
renders the model's proposed regions on a contact sheet, and the reviewer records one class per
region. The mask still comes from the model at IoU 0.910; only the NAME is human. That division is
the whole point - it is the expensive half of labelling that gets skipped, not the cheap half.

Why this is not just "click through a UI"
-----------------------------------------
The bottleneck was never the click. It was that one region at a time on a web page is slow enough
that nobody labels 5,689 photos. A sheet of 24 photos reviewed as a grid is roughly 40x faster per
photo, and it is reviewable: a wrong guess is visible in context, which a bare dropdown never is.

The reviewer's answer is recorded with the evidence that produced it, so a later disagreement about
a label can be re-examined rather than argued about.

Usage:
    venv\\Scripts\\python.exe scripts\\make_label_sheet.py --store outputs/prefill/1 --page 0
    venv\\Scripts\\python.exe scripts\\make_label_sheet.py --store outputs/prefill/3 --page 1
"""
from __future__ import annotations

import argparse
import base64
import io
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))

GARMENT_ID = {"upper_clothes": 4, "dress": 7, "skirt": 5, "pants": 6}
COLOURS = {"upper_clothes": (255, 70, 70), "dress": (255, 170, 40),
           "skirt": (60, 200, 255), "pants": (170, 120, 255)}
NAMES = {"upper_clothes": "UPPER", "dress": "DRESS", "skirt": "SKIRT", "pants": "PANTS"}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--store", type=Path, required=True)
    ap.add_argument("--page", type=int, default=0)
    ap.add_argument("--per-page", type=int, default=12)
    ap.add_argument("--cell", type=int, default=430)
    ap.add_argument("--template", action="store_true",
                    help="also write an empty answer sheet with one line per region")
    ap.add_argument("--only", default="",
                    help="comma-separated classes to keep photos for, e.g. 'skirt,pants'. Reviewing "
                         "at random spends most sheets on dress, which is not short - the gate needs "
                         "3 PHOTOS per class and pants is the binding constraint")
    ap.add_argument("--skip-reviewed", action="store_true",
                    help="leave out photos already answered on an earlier page")
    a = ap.parse_args()

    rows = [json.loads(l) for l in (a.store / "prefill.jsonl").read_text(encoding="utf-8").splitlines()
            if l.strip()]
    rows = [r for r in rows if r["regions"]]

    if a.only:
        want = {c.strip() for c in a.only.split(",") if c.strip()}
        rows = [r for r in rows if any(g["cls"] in want for g in r["regions"])]
    if a.skip_reviewed:
        done = set()
        # EVERY answered page counts, whatever its filter tag. Tagging them apart was wrong: a photo
        # reviewed on the general sheet has already been named, so offering it again on a
        # skirt/pants sheet duplicates it, and a duplicated photo becomes two rows of training data.
        for t in sorted(a.store.glob("labels_page*.jsonl")):
            for line in t.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    r = json.loads(line)
                    if r["regions"] and all(v.get("answer") for v in r["regions"]):
                        done.add(r["photo"])
        before = len(rows)
        rows = [r for r in rows if r["photo"] not in done]
        print(f"skipping {before - len(rows)} already-reviewed photos")
    pages = (len(rows) + a.per_page - 1) // a.per_page
    if a.page >= pages:
        raise SystemExit(f"page {a.page} of {pages}")
    chunk = rows[a.page * a.per_page:(a.page + 1) * a.per_page]

    panels = []
    for r in chunk:
        with Image.open(r["path"]) as im:
            src = im.convert("RGB")
        W, H = r["work_px"]
        img = src.resize((W, H), Image.LANCZOS)
        cache = json.loads((a.store / "regions" / f"{Path(r['photo']).stem}.json")
                           .read_text(encoding="utf-8"))["regions"]
        by_bbox = {tuple(g["bbox"]): g for g in cache}
        ov = np.asarray(img).astype(np.float32)
        tags = []
        for i, reg in enumerate(r["regions"]):
            g = by_bbox.get(tuple(reg["bbox"]))
            if g is None:
                tags.append(f"{i+1}:?")
                continue
            x0, y0, x1, y1 = reg["bbox"]
            m = np.asarray(Image.open(io.BytesIO(base64.b64decode(g["mask"]))).convert("L")) > 127
            blk = ov[y0:y0 + m.shape[0], x0:x0 + m.shape[1]]
            blk[m] = 0.4 * blk[m] + 0.6 * np.array(COLOURS[reg["cls"]], dtype=np.float32)
            tags.append(f"{i+1}:{reg['cls'][:5]}")
        panels.append((Path(r["photo"]).stem, img, Image.fromarray(ov.astype(np.uint8)),
                       " ".join(tags)))

    cols = 4
    pw = a.cell // 2 - 4
    ph = int(pw * panels[0][1].size[1] / panels[0][1].size[0])
    rown = (len(panels) + cols - 1) // cols
    s = Image.new("RGB", (cols * a.cell, rown * (ph + 34) + 30), (250, 249, 246))
    d = ImageDraw.Draw(s)
    d.text((5, 6), f"{a.store.name} page {a.page + 1}/{pages}  -  left original, right the model's "
                   f"region. The MASK is trusted (IoU 0.91). Only the NAME needs you.", fill=(20, 20, 24))
    d.text((5, 18), "answer per numbered region: UPPER / DRESS / SKIRT / PANTS / REJECT   "
                    "(a sari or full-length drape = DRESS)", fill=(70, 70, 80))
    for i, (nm, orig, over, cap) in enumerate(panels):
        x, y = (i % cols) * a.cell, (i // cols) * (ph + 34) + 28
        s.paste(orig.resize((pw, ph), Image.LANCZOS), (x + 2, y))
        s.paste(over.resize((pw, ph), Image.LANCZOS), (x + pw + 8, y))
        d.text((x + 3, y - 26), f"{nm}", fill=(20, 20, 24))
        d.text((x + 3, y - 14), cap[:24], fill=(90, 90, 100))
    tag = f"_{a.only.replace(',', '-')}" if a.only else ""
    out = a.store / f"label_page{a.page:02d}{tag}.png"
    s.save(out)
    print(f"wrote {out}  {s.size[0]}x{s.size[1]}   ({len(chunk)} photos)")

    if a.template:
        tpl = a.store / f"labels_page{a.page:02d}{tag}.jsonl"
        with tpl.open("w", encoding="utf-8") as fh:
            for r in chunk:
                fh.write(json.dumps({
                    "photo": r["photo"], "path": r["path"], "work_px": r["work_px"],
                    "subject": a.store.name, "source": "model_mask_human_name",
                    "regions": [{"index": i + 1, "suggest": reg["cls"], "bbox": reg["bbox"],
                                 "area": reg["area"], "answer": None}
                                for i, reg in enumerate(r["regions"])],
                }) + "\n")
        print(f"wrote {tpl}  answer each `answer` field, then run "
              f"scripts\\apply_label_answers.py")
    return 0


if __name__ == "__main__":
    sys.exit(main())