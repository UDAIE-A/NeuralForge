"""Whole-frame overlays per garment class, so a wrong label is visible in context.

The per-class sheets crop to the mask's bounding box, which is right for judging "is this the right
piece of cloth" and useless for judging "what else did it swallow". Judged on cropped sheets alone,
`upper_clothes` looked plausible on most photos - the crops show a blue top, a sari blouse, a crop
top, all correct. On the full frames those same labels also cover a hat, an open book, a necklace,
bare midriff and, on one photo, most of the lower body including background.

So: two figures per class.
  --mode whole   the whole frame, mask tinted, every Nth photo   -> what it wrongly includes
  --mode tight   a crop around the mask                          -> is this the right piece of cloth

Usage:
    venv\\Scripts\\python.exe scripts\\garment_overlays.py --photos C:/photos --mode whole
    venv\\Scripts\\python.exe scripts\\garment_overlays.py --photos C:/photos --mode tight --class skirt
"""
from __future__ import annotations

import argparse
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT))

from label_garments import GARMENTS, WORK, work_size  # noqa: E402
from progress import progress  # noqa: E402

EXTS = {".jpg", ".jpeg", ".png", ".webp"}
RED = np.array([255, 40, 40])


def tint(img: Image.Image, m: np.ndarray, strength: float = 0.55) -> Image.Image:
    a = np.asarray(img).astype(np.float32)
    if m.any():
        a[m] = (1 - strength) * a[m] + strength * RED
    return Image.fromarray(a.astype(np.uint8))


def sheet(pairs, out: Path, cols: int, cell: int, title: str) -> None:
    rows = (len(pairs) + cols - 1) // cols
    s = Image.new("RGB", (cols * cell, rows * (cell + 14) + 20), (250, 249, 246))
    d = ImageDraw.Draw(s)
    d.text((4, 5), title[:110], fill=(20, 20, 24))
    for i, (cap, im) in enumerate(pairs):
        t = im.copy()
        t.thumbnail((cell - 4, cell - 4))
        x, y = (i % cols) * cell, (i // cols) * (cell + 14) + 18
        s.paste(t, (x + 2, y))
        d.text((x + 3, y - 12), cap[:18], fill=(60, 60, 66))
    out.parent.mkdir(parents=True, exist_ok=True)
    s.save(out)
    print(f"  wrote {out.name}  {s.size[0]}x{s.size[1]}  ({len(pairs)} photos)")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--photos", type=Path, required=True)
    ap.add_argument("--out", type=Path, default=ROOT / "outputs" / "garment_labels" / "overlays")
    ap.add_argument("--mode", choices=["whole", "tight"], default="whole")
    ap.add_argument("--class", dest="cls", default=None,
                    help="one garment class name, e.g. upper_clothes. Default: the four that "
                         "decide garment fitting")
    ap.add_argument("--cols", type=int, default=6)
    ap.add_argument("--cell", type=int, default=200)
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    if not a.photos.is_dir():
        raise SystemExit(f"not a folder: {a.photos}")

    want = ([a.cls] if a.cls else
            ["upper_clothes", "dress", "skirt", "pants"])
    for n in want:
        if n not in GARMENTS.values():
            raise SystemExit(f"unknown class {n!r}; known: {sorted(GARMENTS.values())}")

    from change_clothes import segment

    photos = sorted(p for p in a.photos.rglob("*") if p.suffix.lower() in EXTS and p.is_file())
    if a.limit:
        photos = photos[:a.limit]
    a.out.mkdir(parents=True, exist_ok=True)
    print(f"{len(photos)} photos, classes {want}, mode {a.mode}")
    print(f"progress -> outputs/progress/runs.jsonl\n")

    picked: dict[str, list[tuple[Path, Image.Image, np.ndarray]]] = defaultdict(list)
    with progress("segment", total=len(photos)) as bar:
        for p in photos:
            with Image.open(p) as im:
                src = im.convert("RGB")
                w, h = work_size(*src.size, WORK)
                work = src.resize((w, h), Image.LANCZOS)
            lab = segment(work, "cuda")
            for cid, name in GARMENTS.items():
                if name not in want:
                    continue
                m = np.asarray(lab) == cid
                if m.any():
                    picked[name].append((p, src, m))
            bar.tick(p.name)

    for name in want:
        items = picked.get(name) or []
        if not items:
            print(f"\n{name}: not found in any photo")
            continue
        pairs = []
        for p, src, m in items:
            if a.mode == "whole":
                view = tint(src.resize(m.shape[::-1], Image.LANCZOS), m)
            else:
                ys, xs = np.nonzero(m)
                y0, y1, x0, x1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
                pad = max(8, int(0.15 * max(y1 - y0, x1 - x0)))
                sw, sh = m.shape[1], m.shape[0]
                box = (max(0, x0 - pad) / sw, max(0, y0 - pad) / sh,
                       min(sw, x1 + pad) / sw, min(sh, y1 + pad) / sh)
                crop = src.resize((sw, sh), Image.LANCZOS).crop(
                    (int(box[0] * src.size[0]), int(box[1] * src.size[1]),
                     int(box[2] * src.size[0]), int(box[3] * src.size[1])))
                mm = np.asarray(Image.fromarray((m * 255).astype(np.uint8)).resize(
                    crop.size, Image.NEAREST)) > 127
                view = tint(crop, mm)
            pairs.append((p.stem, view))
        sheet(pairs, a.out / f"{name}_{a.mode}.png", a.cols, a.cell,
              f"{name} - {a.mode} frames, red is where the parser says it is "
              f"({len(pairs)} photos with this label)")
    print(f"\nLook at these whole frames. A label that covers a hat, a book, a necklace or bare "
          f"skin\nis wrong however plausible it looks cropped.")
    return 0


if __name__ == "__main__":
    sys.exit(main())