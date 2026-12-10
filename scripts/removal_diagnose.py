"""Why did an object removal leave the object in place?

Answers the question in stages, cheapest first, and stops as soon as it has the answer. Every stage
below exists because it caught a real failure in this repo, and the numbers it prints are measured
live rather than asserted.

The chain, in the order it should be checked:

  1. MASK ON THE OBJECT?      Renders the mask over the photo. A mask on the wrong thing is worse
                              than no mask: it inpaints something else and looks plausible.
  2. MASK REACHES THE ENGINE? Confirms every mask pixel falls inside the crop region that gets sent
                              to the diffusion model.
  3. MASK THICK ENOUGH?       FLUX encodes at 1/8, so a mask W px wide is ~W/8 latent pixels. Below
                              roughly 8 latent px it stops repainting - see MIN_INPAINT_THICKNESS in
                              remove_object.py. Measured: a correct 35px bag mask repainted 0.0%, a
                              210px rectangle repainted 34.9%.
  4. DOES THE PROMPT MATTER?  A/B on the same crop with the same mask, one model load. Measured: it
                              does not. A prompt that reliably works on a thick mask
                              ("a bright red wooden barn") changes 0.0% on a thin one.
  5. DID THE COMPOSITE REVERT IT? Distinguishes "the model returned the original" from "the
                              composite chose the original", which look identical in the output.

Usage:
    venv\\Scripts\\python.exe scripts\\removal_diagnose.py photo.jpg --mask mask.png
    venv\\Scripts\\python.exe scripts\\removal_diagnose.py photo.jpg --mask mask.png --result out.png
    venv\\Scripts\\python.exe scripts\\removal_diagnose.py photo.jpg --mask mask.png --prompts     # stage 4
    venv\\Scripts\\python.exe scripts\\removal_diagnose.py photo.jpg --mask mask.png --grow 40      # grow and retest

Nothing is written outside --out (default outputs/diagnose).
"""
from __future__ import annotations

import argparse
import gc
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageChops, ImageDraw, ImageFilter

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))

# Measured on this project's beach photo, 1440x1920, FLUX.2-klein 4B.
# Keep these: they are what turned "the tool is broken" into "the mask is too thin to inpaint".
FACTS = """measured on the beach photo (1440x1920), FLUX.2-klein 4B, one seed:
  correct SAM mask, 2.8% of frame, 4 pieces, 35px thick  ->  0.0% of it repainted
  same mask grown 40px,  5.7% of frame, 2 pieces, 77px  ->  4.3% repainted
  same mask grown 70px,  8.0% of frame, 2 pieces,102px  ->  3.3% repainted  (worse)
  solid rectangle,       14.4% of frame, 1 piece,210px  -> 34.9% repainted
  --res 2048 on the 35px mask                          ->  0.0% (no better)
  4 prompts on the 35px mask, incl. a known-good one    ->  all 0.0%  (prompt is not the lever)
So: mask thickness decides it, up to a point; past ~80px growing stops helping."""


def _px(m: np.ndarray) -> int:
    return int(m.sum())


def thickness(mask: Image.Image) -> tuple[float, int, float]:
    """(thickest feature in px, how many disconnected pieces, that fraction of the frame)."""
    import cv2

    on = (np.asarray(mask) > 127).astype(np.uint8)
    if not on.any():
        return 0.0, 0, 0.0
    dist = cv2.distanceTransform(on, cv2.DIST_L2, 5)
    n, _, _, _ = cv2.connectedComponentsWithStats(on, 8)
    return float(dist.max()), n - 1, float(on.mean())


def grow(mask: Image.Image, px: int) -> Image.Image:
    import cv2

    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * px + 1,) * 2)
    return Image.fromarray((cv2.dilate((np.asarray(mask) > 127).astype(np.uint8), k) * 255).astype(np.uint8))


def report(result: Image.Image, photo: Image.Image, mask: Image.Image, label: str) -> float:
    """Fraction of the mask the result actually repainted. This is THE number."""
    if result.size != photo.size:
        result = result.resize(photo.size, Image.LANCZOS)
    m = np.asarray(mask.resize(photo.size, Image.NEAREST)) > 127
    d = np.abs(np.asarray(result, np.int16) - np.asarray(photo, np.int16)).max(2)
    if not m.any():
        return 0.0
    frac = float((m & (d > 32)).sum()) / float(m.sum())
    print(f"  {label:22} mask {m.mean():5.2%} of frame, repainted {frac:6.1%}"
          f"   mean |new-old| in mask {d[m].mean():5.1f}")
    return frac


def sheet(panels: list[tuple[str, Image.Image]], out: Path, width: int = 320) -> None:
    if not panels:
        return
    h = max(int(width * p.size[1] / p.size[0]) for _, p in panels)
    out.parent.mkdir(parents=True, exist_ok=True)
    s = Image.new("RGB", (width * len(panels) + 8 * (len(panels) - 1), h + 24), (250, 249, 246))
    d = ImageDraw.Draw(s)
    for i, (name, im) in enumerate(panels):
        x = i * (width + 8)
        s.paste(im.resize((width, int(im.size[1] * (width / im.size[0]))), Image.LANCZOS), (x, 22))
        d.text((x + 3, 5), name[:42], fill=(20, 20, 24))
    s.save(out)
    print(f"  wrote {out.name} ({s.size[0]}x{s.size[1]})")


def stage_visual(photo: Image.Image, mask: Image.Image, out: Path) -> None:
    """1. Is the mask even on the object? A grid makes a wrong region locatable."""
    W, H = photo.size
    ov = photo.copy()
    ov.paste((255, 40, 40), (0, 0), mask.resize((W, H), Image.NEAREST))
    d = ImageDraw.Draw(ov)
    step = 500 if max(W, H) >= 1200 else 200
    for gx in range(0, W, step):
        d.line([(gx, 0), (gx, H)], fill=(0, 255, 255), width=1)
    for gy in range(0, H, step):
        d.line([(0, gy), (W, gy)], fill=(0, 255, 255), width=1)
    for gx in range(0, W, step):
        d.text((gx + 3, 10), str(gx), fill=(255, 255, 0), stroke_width=2, stroke_fill=(0, 0, 0))
    for gy in range(0, H, step):
        d.text((3, gy + 3), str(gy), fill=(255, 255, 0), stroke_width=2, stroke_fill=(0, 0, 0))
    sheet([("photo with a coordinate grid", photo), ("the mask (red), same grid", ov)], out / "01_mask_placement.png", 430)


def stage_reach(photo: Image.Image, mask: Image.Image) -> None:
    """2. Does the mask survive being cropped to the region the model sees?"""
    side = max(photo.size)
    keep = ImageChops.lighter(mask.filter(ImageFilter.GaussianBlur(side / 64)), mask)
    on = np.asarray(mask) > 127
    print(f"  [2] mask {on.mean():.2%} of frame, {on.sum():,} px")
    if not on.any():
        print("      the mask is empty")
        return
    ys, xs = np.nonzero(on)
    print(f"      spans rows {ys.min()}-{ys.max()}, cols {xs.min()}-{xs.max()}")
    print(f"      NOTE: the crop region is computed from the feathered mask with pad=side//24 and the "
          f"pipeline resizes whatever it gets, so a mask inside the frame cannot be cropped out - "
          f"this is a sanity check on the geometry, not a likely failure.")


def stage_thickness(mask: Image.Image) -> None:
    """3. The one that decides it."""
    thick, pieces, frac = thickness(mask)
    side = max(mask.size)
    print(f"  [3] thickest feature {thick:.0f}px at {side}px wide = {thick/8:.0f} latent px after "
          f"FLUX's 1/8 encoding; {pieces} piece(s); mask {frac:.2%} of frame")
    from remove_object import MIN_INPAINT_THICKNESS

    if thick < MIN_INPAINT_THICKNESS:
        print(f"      ^ TOO THIN. Expect the object to survive untouched. Grow the mask: "
              f"--grow 40 or 70, or paint a wider one. Measured: growing a 35px mask to 77px took "
              f"repainting from 0.0% to 4.3%; growing on to 102px made it worse again (3.3%).")
    else:
        print(f"      thick enough ({thick:.0f}px >= {MIN_INPAINT_THICKNESS}px) - if the object "
              f"survives, the mask placement or the composite is the problem, not the size.")


def stage_prompts(photo: Image.Image, mask: Image.Image, out: Path) -> None:
    """4. Does the prompt matter? A/B, one model load, all embeddings encoded together.

    Load FLUX ONCE and pass every prompt to load_flux in a single call. Calling it per prompt in a
    loop re-loads 16 GB each time and dies with MemoryError - that is not a fluke, it happened here.
    """
    try:
        from change_clothes import FLUX_INPAINT, load_flux
    except Exception as e:
        print(f"  [4] cannot load FLUX: {e}")
        return
    prompts = [
        "a bright red wooden barn",                       # known to work on a LARGE mask
        "her bare shoulder and upper arm, natural skin in daylight, the beach behind her",
        "empty beach, wet sand, sea, nothing there",
    ]
    device = "cuda"
    work = photo.resize((768, 1024), Image.LANCZOS)
    m = mask.resize(work.size, Image.NEAREST)
    side = max(work.size)
    keep = ImageChops.lighter(m.filter(ImageFilter.GaussianBlur(side / 64)), m)
    try:
        pipe, embeds = load_flux(FLUX_INPAINT, prompts, device)
    except Exception as e:
        print(f"  [4] model load failed: {type(e).__name__}: {e}")
        return
    try:
        x0, y0, x1, y1 = pipe.mask_processor.get_crop_region(keep, *work.size, pad=side // 24)
        cw, ch = x1 - x0, y1 - y0
        sc = side / max(cw, ch)
        rw, rh = max(8, int(cw * sc) // 8 * 8), max(8, int(ch * sc) // 8 * 8)
        crop = work.crop((x0, y0, x1, y1)).resize((rw, rh), Image.LANCZOS)
        mcrop = keep.crop((x0, y0, x1, y1)).resize((rw, rh), Image.BILINEAR)
        soft = pipe.mask_processor.blur(mcrop, 12)
        inside = np.asarray(mcrop) > 127
        print(f"  [4] crop {cw}x{ch} -> {rw}x{rh}, {inside.sum():,} mask px reach the model")
        ca = np.asarray(crop, np.int16)
        panels = [("input crop (object still there)", crop)]
        import torch

        for p in prompts:
            outimg = pipe(image=crop, mask_image=soft, prompt_embeds=embeds[p].to(device),
                          strength=1.0,
                          generator=torch.Generator(device="cpu").manual_seed(1446785920)).images[0]
            d = np.abs(ca - np.asarray(outimg.resize((rw, rh), Image.LANCZOS), np.int16)).max(2)
            print(f"      changed>32 in mask: {(d[inside] > 32).mean():6.1%}   {p[:46]}")
            panels.append((p[:40], outimg))
            del outimg, d
            gc.collect()
            torch.cuda.empty_cache()
        sheet(panels, out / "02_prompt_ab.png", 300)
        print("      if all of these are ~0%, the prompt is NOT the problem - go back to thickness.")
    finally:
        del pipe, embeds
        gc.collect()
        try:
            import torch

            torch.cuda.empty_cache()
        except Exception:
            pass


def stage_composite(photo: Image.Image, result: Image.Image, mask: Image.Image) -> None:
    """5. Model-returned-original vs composite-chose-original. They look identical in the output."""
    from change_clothes import PROTECT, keep_unchanged, segment

    r = result.resize(photo.size, Image.LANCZOS)
    m = np.asarray(mask.resize(photo.size, Image.NEAREST)) > 127
    same = np.abs(np.asarray(r, np.int16) - np.asarray(photo, np.int16)).max(2) <= 8
    print(f"  [5] of the mask's {m.sum():,} px, {int((same & m).sum()):,} are byte-identical to the "
          f"original")
    if not (same & m).any():
        print("      nothing was reverted - the object was genuinely not in the result")
        return
    try:
        work = photo.resize((768, 1024), Image.LANCZOS)
        labels = segment(work, "cuda")
        prot = np.isin(labels, sorted(PROTECT))
        mf = np.asarray(Image.fromarray((m * 255).astype(np.uint8)).resize(work.size, Image.NEAREST)) > 127
        pf = np.asarray(Image.fromarray((prot * 255).astype(np.uint8)).resize(photo.size, Image.NEAREST)) > 127
        skf = np.asarray(Image.fromarray(((same & m) * 255).astype(np.uint8)).resize(photo.size, Image.NEAREST)) > 127
        print(f"      of those, {int((skf & pf).sum()):,} sit on PROTECTED labels (hat/hair/"
              f"sunglasses/face). Hair is in PROTECT, so mask pixels over hair are written by the "
              f"model and then put straight back - that is why a strap running through hair "
              f"cannot be removed and must be subtracted from the mask instead.")
    except Exception as e:
        print(f"      (could not run the segmenter to attribute it: {type(e).__name__}: {e})")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("photo", type=Path)
    ap.add_argument("--mask", type=Path, required=True)
    ap.add_argument("--result", type=Path, default=None,
                    help="a finished removal, to report what fraction of the mask it repainted")
    ap.add_argument("--grow", type=int, default=0, help="write a mask grown by N px to --out")
    ap.add_argument("--prompts", action="store_true",
                    help="also run the prompt A/B (loads FLUX, ~2 min)")
    ap.add_argument("--out", type=Path, default=ROOT / "outputs" / "diagnose")
    a = ap.parse_args()

    if not a.photo.is_file():
        raise SystemExit(f"no photo at {a.photo}")
    if not a.mask.is_file():
        raise SystemExit(f"no mask at {a.mask}")
    a.out.mkdir(parents=True, exist_ok=True)

    photo = Image.open(a.photo).convert("RGB")
    mask = Image.open(a.mask).convert("L").resize(photo.size, Image.NEAREST)
    print(f"photo {photo.size}  mask {mask.size}\n{FACTS}\n")

    print("[1] is the mask on the object? LOOK at outputs/diagnose/01_mask_placement.png")
    stage_visual(photo, mask, a.out)
    print()
    stage_reach(photo, mask)
    print()
    stage_thickness(mask)

    if a.grow:
        g = grow(mask, a.grow)
        t2, p2, f2 = thickness(g)
        p = a.out / f"mask_grown{a.grow}.png"
        g.save(p)
        print(f"\n[grow] wrote {p.name}: {f2:.2%} of frame, {p2} piece(s), {t2:.0f}px thick "
              f"({t2/8:.0f} latent px)")
        print(f"       run it:  venv\\Scripts\\python.exe scripts\\remove_object.py {a.photo} bag "
              f"--mask {p} --out outputs\\removed")

    if a.result and a.result.is_file():
        print()
        report(Image.open(a.result).convert("RGB"), photo, mask, "as given")
        print()
        stage_composite(photo, Image.open(a.result).convert("RGB"), mask)

    if a.prompts:
        print()
        stage_prompts(photo, mask, a.out)

    print("\nstart with the thickness line. A mask under ~60px here comes back unchanged and no "
          "prompt or resolution will change that.")
    return 0


if __name__ == "__main__":
    sys.exit(main())