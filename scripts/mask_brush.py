"""The mask brush, as its own route the Studio can call.

    venv/Scripts/python.exe scripts/mask_brush.py photo.jpg
    venv/Scripts/python.exe scripts/mask_brush.py photo.jpg bag --seed-mask

Why this is separate from both `remove_object.py` and the inspection tab. The detector is
unreliable on the objects people actually ask about - measured on a canvas tote it returned
1,451 px, 0.33% of the frame, of which 112 of 156 occupied rows were under 12 px wide, and the
bag's body was missed almost entirely. A thin canvas strap and a handbag are not the same thing,
and the label map was trained on handbags. So the mask has to be paintable, and painting needs
either a GUI or a file.

This is the file route: it detects, writes the mask, and prints exactly where to paint. The
removal script already accepts `--mask <file>`, and the Inspect tab posts one, so this fills the
gap without a widget. It exists so that the workflow has one honest answer to "the detector was
wrong" - paint it yourself - rather than a wrong answer wearing a confidence.

Writes `<out>/<stem>_mask.png` (white = repaint) and `<stem>_mask_preview.png` (the same mask
tinted red over the photo, so the thing to paint is obvious).
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
from change_clothes import LABELS, fit_image, segment  # noqa: E402
from devices import muted, pick_device, quiet  # noqa: E402

quiet()

from remove_object import FILL, NEGATIVE_REMOVE, OBJECTS  # noqa: E402


def seed(img: Image.Image, object_name: str, label_id: int, grow: int) -> tuple[Image.Image, dict]:
    """The detector's mask as a starting point. Same reporting as remove_object, so the gap
    between what was found and what is really there is visible in the numbers, not guessed at."""
    import cv2

    labels = segment(img, "cpu")
    m = (labels == label_id).astype(np.uint8) * 255
    info: dict = {"label": label_id, "label_name": LABELS.get(label_id, "?"),
                  "pixels": int((m > 0).sum())}
    if not m.any():
        info["found"] = False
        return Image.fromarray(m), info
    info["found"] = True
    ys, xs = np.nonzero(m)
    info.update(rows=len(np.unique(ys)), bbox=[int(xs.min()), int(ys.min()),
                                               int(xs.max()), int(ys.max())])
    per_row = np.bincount(ys, minlength=labels.shape[0])
    info["thin_rows"] = int((per_row[per_row > 0] < 12).sum())
    if grow > 0:
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * grow + 1,) * 2)
        m = cv2.dilate(m, k)
    info["after_grow"] = int((m > 0).sum())
    return Image.fromarray(m), info


def report(info: dict, arr: np.ndarray, shape: tuple[int, int]) -> None:
    pct = float(arr.mean())
    if not info["found"]:
        print("The detector found nothing. Paint the whole thing - the mask is empty on purpose.")
        return
    print(f"seed mask: {info['pixels']} px of {info['label_name']} over {info['rows']} rows, "
          f"{info['thin_rows']} under 12 px wide")
    if info["thin_rows"] > info["rows"] * 0.5:
        print("  ^ mostly strap. This is a partial mask: a label map trained on handbags does not")
        print("    see a canvas tote's body, so expect to paint most of it yourself.")
    print(f"after growing: {pct:.2%} of the frame")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("image", type=Path)
    ap.add_argument("object", nargs="?", choices=sorted(OBJECTS),
                    help="seed the mask from this label instead of starting empty")
    ap.add_argument("--grow", type=int, default=8)
    ap.add_argument("--res", type=int, default=1024)
    ap.add_argument("--out", type=Path, default=Path("outputs/masks"))
    ap.add_argument("--no-preview", action="store_true")
    args = ap.parse_args(argv)

    if not args.image.exists():
        print(f"no such photo: {args.image}")
        return 1
    src = Image.open(args.image).convert("RGB")
    img = fit_image(src, args.res)
    args.out.mkdir(parents=True, exist_ok=True)
    stem = args.image.stem

    if args.object:
        mask, info = seed(img, args.object, OBJECTS[args.object], args.grow)
        report(info, np.asarray(mask) > 127, img.size)
        print(f"\nfill to generate where it was: {FILL.get(args.object, 'the background')}")
        print(f"kept out of the result:       {NEGATIVE_REMOVE[:60]}…")
    else:
        mask = Image.new("L", img.size, 0)
        print("empty mask - paint the whole object yourself")

    mask_path = args.out / f"{stem}_mask.png"
    mask.save(mask_path)
    print(f"\nmask      {mask_path}")

    if not args.no_preview:
        preview = src.convert("RGB").copy()
        preview.paste((255, 40, 40), (0, 0), mask.resize(src.size, Image.NEAREST))
        pv = args.out / f"{stem}_mask_preview.png"
        preview.save(pv)
        print(f"preview   {pv}   (the red is what will be repainted)")

    print(f"\nPaint white over everything you want gone, save {mask_path.name}, then:")
    if args.object:
        print(f"  venv\\Scripts\\python.exe scripts\\remove_object.py {args.image} {args.object} "
              f"--mask {mask_path}")
    else:
        print(f"  venv\\Scripts\\python.exe scripts\\remove_object.py {args.image} bag "
              f"--mask {mask_path} --fill \"bare shoulder, the sea behind\"")
    print("\nWhite is repainted. Anything black is left byte-for-byte identical, so err towards "
          "covering a little more than the object rather than less.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
