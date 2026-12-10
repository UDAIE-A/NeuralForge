"""A visual checker for generated images that answers "is this right?" rather than "did it change?"

Consolidates the throwaway probes from the object-removal work - sbs, residual, zoom_preview,
mask_coverage_zoom, crop_sbs, grid, sam_result, where_was_mask - into one tool, because they all
do the same thing: put two images next to each other at a scale where a person can tell.

That is not a substitute for reasoning, it is the thing that catches reasoning going wrong. Measured
on this project: SD1.5 repainted 59.2% of the mask where FLUX repainted 4.3%, and every number said
SD1.5 had won until someone looked at the two images and saw it had replaced the bag with a grey
slab and deleted a shoulder.

Usage:
    # the whole comparison, at three zooms
    venv\\Scripts\\python.exe scripts\\probe_kit.py photo.jpg --mask mask.png --result out.png

    # where is this object? labelled grid, for aiming a click
    venv\\Scripts\\python.exe scripts\\probe_kit.py photo.jpg --grid

    # zoom on one region, 1:1 against the original
    venv\\Scripts\\python.exe scripts\\probe_kit.py photo.jpg --result out.png \\
        --zoom 0.68,0.58,1.0,1.0

    # what changed, and where, as one figure
    venv\\Scripts\\python.exe scripts\\probe_kit.py photo.jpg --mask mask.png --result out.png --diff

Writes under --out (default temp/probe). Look at the output.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageChops, ImageDraw, ImageFilter

ROOT = Path(__file__).resolve().parent.parent


def load(p: Path, size: tuple[int, int] | None = None) -> Image.Image:
    im = Image.open(p).convert("RGB")
    return im.resize(size, Image.LANCZOS) if size else im


def fit(im: Image.Image, w: int) -> Image.Image:
    return im.resize((w, max(1, int(im.size[1] * (w / im.size[0])))), Image.LANCZOS)


def grid_overlay(photo: Image.Image, step: int | None = None) -> Image.Image:
    """A labelled coordinate grid, so a click can be read off the image instead of guessed.

    Guessing coordinates is what put an earlier mask on her arm instead of the bag. SAM takes a
    click or a box; both have to be aimed at something, and the only reliable way to aim is to see
    where the coordinate lands.
    """
    W, H = photo.size
    step = step or (500 if max(W, H) >= 1200 else 200)
    ov = photo.copy()
    d = ImageDraw.Draw(ov)
    for x in range(0, W, step):
        d.line([(x, 0), (x, H)], fill=(0, 255, 255), width=1)
        d.text((x + 3, 10), str(x), fill=(255, 255, 0), stroke_width=2, stroke_fill=(0, 0, 0))
    for y in range(0, H, step):
        d.line([(0, y), (W, y)], fill=(0, 255, 255), width=1)
        d.text((3, y + 3), str(y), fill=(255, 255, 0), stroke_width=2, stroke_fill=(0, 0, 0))
    return ov


def sheet(panels: list[tuple[str, Image.Image]], out: Path, width: int = 380,
          rows: int = 0) -> Path:
    """panels of (caption, image). rows=0 puts them all side by side."""
    out.parent.mkdir(parents=True, exist_ok=True)
    if rows:
        per = rows
        groups = [panels[i:i + per] for i in range(0, len(panels), per)]
        w = width
        hh = [max(fit(im, w).size[1] for _, im in g) + 22 for g in groups]
        s = Image.new("RGB", (w * per + 8 * (per - 1), sum(hh) + 4), (250, 249, 246))
        d = ImageDraw.Draw(s)
        y = 2
        for g, rh in zip(groups, hh):
            for i, (cap, im) in enumerate(g):
                x = i * (w + 8)
                s.paste(fit(im, w), (x, y + 20))
                d.text((x + 3, y + 4), cap[:46], fill=(20, 20, 24))
            y += rh
        s.save(out)
    else:
        hs = [fit(im, width).size[1] for _, im in panels]
        s = Image.new("RGB", (width * len(panels) + 8 * (len(panels) - 1), max(hs) + 22),
                      (250, 249, 246))
        d = ImageDraw.Draw(s)
        for i, (cap, im) in enumerate(panels):
            x = i * (width + 8)
            s.paste(fit(im, width), (x, 20))
            d.text((x + 3, 4), cap[:46], fill=(20, 20, 24))
        s.save(out)
    print(f"  wrote {out} ({s.size[0]}x{s.size[1]})")
    return out


def zoom(photo: Path, result: Path, mask: Path | None, box: tuple[float, float, float, float],
         out: Path, width: int) -> None:
    """One region, 1:1, three panels. The only view that settles "is it actually gone?"."""
    src = load(photo)
    W, H = src.size
    x0, y0, x1, y1 = int(W * box[0]), int(H * box[1]), int(W * box[2]), int(H * box[3])
    b = (x0, y0, x1, y1)
    res = load(result, (W, H))
    panels = [("original (1:1 crop)", src.crop(b)), ("result (1:1 crop)", res.crop(b))]
    if mask is not None:
        m = Image.open(mask).convert("L").resize((W, H), Image.NEAREST)
        ov = src.crop(b)
        ov.paste((255, 40, 40), (0, 0), m.crop(b))
        panels.insert(1, ("the mask (red) - 1:1", ov))
    sheet(panels, out, width)


def diff_map(photo: Path, result: Path, mask: Path | None, out: Path) -> None:
    """What changed, at a glance: a heat map plus the three numbers that matter."""
    src = load(photo)
    W, H = src.size
    a = np.asarray(src, np.int16)
    b = np.asarray(load(result, (W, H)), np.int16)
    d = np.abs(a - b).max(2)
    hm = np.zeros((H, W, 3), np.uint8)
    hm[..., 0] = np.clip(d * 6, 0, 255)
    hm[..., 1] = np.clip(d * 2, 0, 255)
    heat = Image.fromarray(hm)
    panels = [("original", src), ("|new-old| x6 (red = changed)", heat)]
    if mask is not None:
        ov = src.copy()
        ov.paste((255, 40, 40), (0, 0), Image.open(mask).convert("L").resize((W, H), Image.NEAREST))
        panels.insert(1, ("mask (red)", ov))
    sheet(panels, out, 380)
    m = np.asarray(Image.open(mask).convert("L").resize((W, H), Image.NEAREST)) > 127 if mask else None
    ch = d > 32
    print(f"  max |new-old| {int(d.max())}; changed>32 {int(ch.sum()):,} px ({ch.mean():.3%})")
    if m is not None and m.any():
        print(f"  inside the mask: {(m & ch).sum():,} ({(m & ch).sum()/m.sum():.1%}); "
              f"outside: {(~m & ch).sum():,}")
        print("  a high inside-number is not proof of a good result - see docs/OBJECT_REMOVAL.md")


def thickness(mask: Image.Image) -> tuple[float, int]:
    import cv2

    on = (np.asarray(mask) > 127).astype(np.uint8)
    if not on.any():
        return 0.0, 0
    dist = cv2.distanceTransform(on, cv2.DIST_L2, 5)
    n, _, _, _ = cv2.connectedComponentsWithStats(on, 8)
    return float(dist.max()), n - 1


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("photo", type=Path)
    ap.add_argument("--mask", type=Path, default=None)
    ap.add_argument("--result", type=Path, default=None)
    ap.add_argument("--grid", action="store_true", help="labelled coordinate grid, to aim a click")
    ap.add_argument("--diff", action="store_true", help="what changed, as a heat map")
    ap.add_argument("--zoom", type=str, default=None, metavar="X0,Y0,X1,Y1",
                    help="fractions of the frame, e.g. 0.68,0.58,1.0,1.0")
    ap.add_argument("--bbox", action="store_true",
                    help="zoom to the mask's own bounding box, padded")
    ap.add_argument("--width", type=int, default=380)
    ap.add_argument("--out", type=Path, default=ROOT / "temp" / "probe")
    a = ap.parse_args()

    if not a.photo.is_file():
        raise SystemExit(f"no photo at {a.photo}")
    for p in (a.mask, a.result):
        if p is not None and not p.is_file():
            raise SystemExit(f"no such file: {p}")
    a.out.mkdir(parents=True, exist_ok=True)
    src = load(a.photo)
    W, H = src.size
    stem = a.photo.stem
    print(f"{a.photo.name}  {W}x{H}")

    if a.mask:
        m = np.asarray(Image.open(a.mask).convert("L").resize((W, H), Image.NEAREST)) > 127
        t, pieces = thickness(Image.fromarray((m * 255).astype(np.uint8)))
        print(f"mask {m.mean():.2%} of frame, {int(m.sum()):,} px, {pieces} piece(s), "
              f"thickest {t:.0f}px = {t/8:.0f} latent px after FLUX's 1/8 encoding")
        if t < 60:
            print("  ^ thin. Below ~60px (8 latent px) the inpainter often returns the object "
                  "unchanged. Grow it, or see docs/OBJECT_REMOVAL.md")

    if a.grid:
        sheet([("labelled grid, every 500px", grid_overlay(src))], a.out / f"{stem}_grid.png", a.width)

    if a.diff and a.result:
        diff_map(a.photo, a.result, a.mask, a.out / f"{stem}_diff.png")

    if a.zoom and a.result:
        box = tuple(float(v) for v in a.zoom.split(","))
        if len(box) != 4 or not all(0 <= v <= 1 for v in box) or box[2] <= box[0] or box[3] <= box[1]:
            raise SystemExit("--zoom wants four fractions in 0..1 with x1>x0 and y1>y0")
        zoom(a.photo, a.result, a.mask, box, a.out / f"{stem}_zoom.png", a.width)

    if a.bbox and a.mask and a.result:
        m = np.asarray(Image.open(a.mask).convert("L").resize((W, H), Image.NEAREST)) > 127
        ys, xs = np.nonzero(m)
        if len(ys):
            pad = 40
            box = (max(0, (xs.min() - pad) / W), max(0, (ys.min() - pad) / H),
                   min(1, (xs.max() + pad) / W), min(1, (ys.max() + pad) / H))
            zoom(a.photo, a.result, a.mask, box, a.out / f"{stem}_bbox.png", a.width)

    if a.result and not (a.diff or a.zoom or a.bbox):
        res = load(a.result, (W, H))
        panels = [("original", src)]
        if a.mask:
            ov = src.copy()
            ov.paste((255, 40, 40), (0, 0), Image.open(a.mask).convert("L").resize((W, H), Image.NEAREST))
            panels.append(("mask (red)", ov))
        panels.append(("result", res))
        sheet(panels, a.out / f"{stem}_sbs.png", a.width)

    if not any((a.grid, a.diff, a.zoom, a.bbox, a.result)):
        sheet([("original", src)], a.out / f"{stem}.png", a.width)
    print("Look at the output. Every number this project has printed was consistent with a "
          "visibly wrong result at least once.")
    return 0


if __name__ == "__main__":
    sys.exit(main())