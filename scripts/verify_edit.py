"""Verify a generated image against its own source: did it change what it was told to change?

Consolidates four throwaway probes from the object-removal work into one tool, because every one of
them answers a question you have to ask before believing a result:

    --leak       did it change anything OUTSIDE the mask?
    --repaint    did it change anything INSIDE the mask? (the number most easily misread)
    --halo       are the stray pixels a visible halo, or the matched grain the composite adds on
                 purpose?
    --sheets     render original / mask / result / side-by-side so the answer can be looked at,
                 because every number here can be satisfied by a result that is visibly worse.

`--repaint` is the one to distrust most. Measured on this project: SD1.5 repainted 59.2% of a mask
where FLUX repainted 4.3%, and SD1.5's output was obviously worse - it replaced the bag with a grey
slab and deleted a shoulder. Percentage changed measures damage as readily as it measures success.
Always render the sheet.

Usage:
    venv\\Scripts\\python.exe scripts\\verify_edit.py photo.jpg mask.png result.png
    venv\\Scripts\\python.exe scripts\\verify_edit.py photo.jpg mask.png result.png --sheets --out temp/verify

Exits non-zero on a leak, so it can gate a pipeline.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageChops, ImageDraw, ImageFilter

ROOT = Path(__file__).resolve().parent.parent

# Thresholds, and why each is where it is. These are measurements, not preferences.
GRAIN_LEVELS = 8          # a few levels out of 255 is sensor-grain matching doing its job
GRAIN_FAR_PX = 48         # how far outside the mask counts as "far"; the composite feathers ~3x side/64
HALO_BLOB_PX = 40         # a contiguous patch this size is visible; scattered singles are not


def load(photo: Path, mask: Path | None, result: Path) -> tuple[np.ndarray, np.ndarray | None, np.ndarray]:
    a = np.asarray(Image.open(photo).convert("RGB"), np.int16)
    b = np.asarray(Image.open(result).convert("RGB").resize((a.shape[1], a.shape[0]),
                                                             Image.LANCZOS), np.int16)
    m = None
    if mask is not None:
        m = np.asarray(Image.open(mask).convert("L").resize((a.shape[1], a.shape[0]), Image.NEAREST)) > 127
    return a, m, b


def dilate(on: np.ndarray, px: int) -> np.ndarray:
    g = on.copy()
    for _ in range(px):
        n = g.copy()
        n[1:, :] |= g[:-1, :]
        n[:-1, :] |= g[1:, :]
        n[:, 1:] |= g[:, :-1]
        n[:, :-1] |= g[:, 1:]
        g = n
    return g


def blobs(on: np.ndarray) -> np.ndarray:
    """8-connected component sizes, without scipy."""
    import cv2

    n, lab, stats, _ = cv2.connectedComponentsWithStats(on.astype(np.uint8), 8)
    return np.sort(stats[1:, 4])[::-1] if n > 1 else np.array([])


def check_leak(d: np.ndarray, changed: np.ndarray, m: np.ndarray | None) -> bool:
    if m is None:
        return True
    far = changed & ~dilate(m, GRAIN_FAR_PX)
    total = int(changed.sum())
    print(f"\n[leak] changed {total:,} px ({changed.mean():.3%})")
    print(f"       {int((changed & dilate(m, GRAIN_FAR_PX)).sum()):,} within {GRAIN_FAR_PX}px of the mask")
    print(f"       {int(far.sum()):,} further out ({far.sum()/max(1,total):.2%} of all changes)")
    if not far.any():
        print("VERDICT clean - nothing changed outside the mask at all")
        return True
    vals = d[far]
    med = float(np.median(vals))
    frac = float(far.sum() / max(1, total))
    ys, xs = np.nonzero(far)
    print(f"       magnitude median {med:.0f}, max {int(vals.max())}, at rows {ys.min()}-{ys.max()}, "
          f"cols {xs.min()}-{xs.max()}")
    if frac < 0.01 and med <= GRAIN_LEVELS:
        print(f"VERDICT clean - scattered, {med:.0f} levels, under 1%. That is match_grain() working.")
        return True
    print(f"VERDICT LEAKED - {frac:.1%} of changes this far out at median {med:.0f}")
    return False


def check_halo(d: np.ndarray, changed: np.ndarray, m: np.ndarray | None) -> bool:
    if m is None:
        return True
    far = changed & ~dilate(m, GRAIN_FAR_PX)
    if not far.any():
        print(f"\n[halo] nothing outside the mask to judge")
        return True
    sizes = blobs(far)
    vals = d[far]
    big = int((sizes > HALO_BLOB_PX).sum())
    print(f"\n[halo] {len(sizes)} blob(s); largest {int(sizes[0])} px; "
          f"{int((sizes <= 4).sum())} of them 4px or smaller")
    print(f"       magnitude median {np.median(vals):.0f}, p95 {np.percentile(vals, 95):.0f}, "
          f"max {int(vals.max())}")
    if big == 0:
        print(f"VERDICT no halo - nothing contiguous over {HALO_BLOB_PX}px")
        return True
    print(f"VERDICT HALO - {big} blob(s) over {HALO_BLOB_PX}px, largest {int(sizes[0])}px")
    return False


def check_repaint(d: np.ndarray, m: np.ndarray | None) -> float:
    print(f"\n[repaint] max channel difference anywhere: {int(d.max())}")
    if m is None:
        return 0.0
    if not m.any():
        print("VERDICT the mask is empty - nothing could have been removed")
        return 0.0
    changed = d > 32
    frac = float((m & changed).sum()) / float(m.sum())
    print(f"          mask is {m.mean():.2%} of the frame, {int(m.sum()):,} px")
    print(f"          {int((m & changed).sum()):,} of those changed by >32/255 = {frac:.1%}")
    print(f"          mean |new-old| inside the mask: {d[m].mean():.1f}")
    from scripts.remove_object import MIN_INPAINT_THICKNESS

    import cv2

    dist = cv2.distanceTransform(m.astype(np.uint8), cv2.DIST_L2, 5)
    print(f"          thickest mask feature: {dist.max():.0f}px = {dist.max()/8:.0f} latent px "
          f"(FLUX encodes at 1/8; below ~{MIN_INPAINT_THICKNESS//8} it stops repainting)")
    if frac < 0.01:
        print("VERDICT the object probably survived - see docs/OBJECT_REMOVAL.md, mask thickness "
              "is the usual cause, not the prompt")
    else:
        print("NOTE a high number here is NOT proof of a good result. Measured on this project: "
              "SD1.5 scored 59.2% and FLUX 4.3%, and SD1.5 was visibly worse. Render the sheet.")
    return frac


def sheets(photo: Path, mask: Path | None, result: Path, a: np.ndarray, m: np.ndarray | None,
           out: Path) -> None:
    W, H = a.shape[1], a.shape[0]
    src = Image.fromarray(a.astype(np.uint8))
    res = Image.fromarray(np.asarray(Image.open(result).convert("RGB").resize((W, H), Image.LANCZOS)))
    panels: list[tuple[str, Image.Image]] = [("original", src)]
    if m is not None:
        ov = src.copy()
        ov.paste((255, 40, 40), (0, 0), Image.fromarray((m * 255).astype(np.uint8)))
        panels.append(("the mask (red) - what it was told to change", ov))
    panels.append(("result", res))

    side = Image.new("RGB", (W * 2 + 10, H), (250, 249, 246))
    side.paste(src, (0, 0))
    side.paste(res, (W + 10, 0))
    panels.append(("original | result", side))
    out.mkdir(parents=True, exist_ok=True)
    for name, im in panels:
        p = out / (name.split("(")[0].split("|")[0].strip().replace(" ", "_") + ".png")
        if p.exists():
            p = out / f"{p.stem}_{len(list(out.glob(p.stem + '*.png')))}{p.suffix}"
        im.save(p)
        print(f"  wrote {p}")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("photo", type=Path)
    ap.add_argument("result", type=Path)
    ap.add_argument("--mask", type=Path, default=None,
                    help="without it, only the overall difference can be reported")
    ap.add_argument("--sheets", action="store_true", help="write the images so this can be looked at")
    ap.add_argument("--out", type=Path, default=ROOT / "temp" / "verify")
    ap.add_argument("--leak-only", action="store_true",
                    help="exit non-zero on a leak and nothing else; for gating a pipeline")
    a = ap.parse_args()

    for p in (a.photo, a.result):
        if not p.is_file():
            raise SystemExit(f"no such file: {p}")
    if a.mask is not None and not a.mask.is_file():
        raise SystemExit(f"no such file: {a.mask}")

    sys.path.insert(0, str(ROOT))
    src, m, out = load(a.photo, a.mask, a.result)
    d = np.abs(out - src).max(2)
    changed = d > 2
    print(f"source {src.shape[1]}x{src.shape[0]}" + (f"   mask {m.mean():.2%} of the frame" if m is not None else "   (no mask given)"))

    ok = True
    check_repaint(d, m)
    ok &= check_leak(d, changed, m)
    check_halo(d, changed, m)
    if a.sheets:
        sheets(a.photo, a.mask, a.result, src, m, a.out)
    return 0 if (ok or a.leak_only) else 1


if __name__ == "__main__":
    sys.exit(main())