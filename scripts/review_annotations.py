"""Render the human annotations over the photos, so the ground truth can be judged by eye.

The numbers say 12 photos and 74 regions. That is not evidence of anything: this session has already
produced three confident numbers that turned out to describe nothing - a "32% repainted" that was the
inpainter faithfully erasing three birds, an "on_person 0.00" I insisted was a bug in the check, and
a "99.999% of frame union" that was the background.

So: draw the labels on the photos. One figure, whole frames, every photo. If a region labelled
`dress` covers a wall, that is visible here and in no summary number.

Usage:
    venv\\Scripts\\python.exe scripts\\review_annotations.py
    venv\\Scripts\\python.exe scripts\\review_annotations.py --photos C:/photos --cell 260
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

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
from progress import progress  # noqa: E402

COLOURS = {7: (255, 170, 40), 4: (255, 70, 70), 5: (60, 200, 255), 6: (170, 120, 255)}
NAMES = {7: "dress", 4: "upper_clothes", 5: "skirt", 6: "pants"}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--annotations", type=Path, default=ROOT / "outputs" / "annotations")
    ap.add_argument("--out", type=Path, default=ROOT / "outputs" / "annotations" / "review.png")
    ap.add_argument("--cols", type=int, default=4)
    ap.add_argument("--cell", type=int, default=300)
    a = ap.parse_args()
    from PIL import Image, ImageDraw

    lf = a.annotations / "annotations.jsonl"
    rd = a.annotations / "regions"
    if not lf.is_file():
        print(f"missing {lf}")
        return 1
    rows = [json.loads(l) for l in lf.read_text(encoding="utf-8").splitlines() if l.strip()]
    man = a.annotations / "manifest.json"
    photos_dir = Path(json.loads(man.read_text(encoding="utf-8"))["photos_dir"]) if man.is_file() else None

    panels = []
    with progress("render annotations", total=len(rows)) as bar:
        for r in rows:
            labs = r.get("labels") or []
            rp = rd / f"{Path(r['photo']).stem}.json"
            if not labs or not rp.is_file():
                bar.tick(f"{r['photo']}: no labels")
                continue
            reg = json.loads(rp.read_text(encoding="utf-8"))
            by_box = {tuple(g["bbox"]): g for g in reg["regions"]}
            W, H = reg["work_px"]
            lab = np.zeros((H, W), np.uint8)
            for v in labs:
                g = by_box.get(tuple(v["bbox"]))
                if g is None:
                    continue
                m = np.asarray(Image.open(io.BytesIO(base64.b64decode(g["mask"])))) > 127
                x0, y0 = v["bbox"][0], v["bbox"][1]
                sub = lab[y0:y0 + m.shape[0], x0:x0 + m.shape[1]]
                sub[m] = {"upper_clothes": 4, "dress": 7, "skirt": 5, "pants": 6}[v["cls"]]
            src = None
            if photos_dir and (photos_dir / r["photo"]).is_file():
                with Image.open(photos_dir / r["photo"]) as im:
                    src = im.convert("RGB").resize((W, H), Image.LANCZOS)
            if src is None:
                src = Image.new("RGB", (W, H), (40, 40, 44))
            ov = np.asarray(src).astype(np.float32)
            for cid, col in COLOURS.items():
                m = lab == cid
                if m.any():
                    ov[m] = 0.45 * ov[m] + 0.55 * np.array(col)
            panels.append((r["photo"],
                           Image.fromarray(ov.astype(np.uint8)),
                           " ".join(sorted({NAMES.get(c, "?") for c in lab[lab > 0].tolist()}))))
            bar.tick(f"{r['photo']}: {len(labs)} regions -> {panels[-1][2]}")

    if not panels:
        print("nothing labelled")
        return 1
    cols = a.cols
    rown = (len(panels) + cols - 1) // cols
    cell = a.cell
    ch = int(cell * panels[0][1].size[1] / panels[0][1].size[0])
    sheet = Image.new("RGB", (cols * cell, rown * (ch + 22) + 24), (250, 249, 246))
    d = ImageDraw.Draw(sheet)
    d.text((5, 5), "human garment annotations, tinted on the photo  -  "
                   "if a region covers a wall or a face, it is wrong and visible here",
           fill=(20, 20, 24))
    for i, (name, im, cap) in enumerate(panels):
        x, y = (i % cols) * cell, (i // cols) * (ch + 22) + 22
        t = im.resize((cell - 4, ch - 4))
        sheet.paste(t, (x + 2, y))
        d.text((x + 3, y + ch - 1), f"{name[-13:]}  {cap}", fill=(50, 50, 56))
    a.out.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(a.out)
    print(f"\nwrote {a.out}  {sheet.size[0]}x{sheet.size[1]}  ({len(panels)} photos)")

    cov = Counter()
    for r in rows:
        for v in (r.get("labels") or []):
            cov[v["cls"]] += 1
    tot = sum(cov.values())
    print("\nclass distribution - this is what a fine-tune would learn from:")
    for k, n in cov.most_common():
        print(f"  {k:<16}{n:>4}  {n/max(1,tot):>5.0%}")
    missing = [c for c in ("upper_clothes", "dress", "skirt", "pants") if not cov.get(c)]
    if missing:
        print(f"\n  no examples of: {', '.join(missing)}")
        print("  A class with zero examples cannot be learned, so a fine-tune on this set would")
        print("  only ever predict the class that dominates. Label more of the other three, or")
        print("  drop them from the label space and say so.")
    return 0


if __name__ == "__main__":
    sys.exit(main())