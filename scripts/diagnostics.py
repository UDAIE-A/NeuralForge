"""Diagnostics that need a model loaded, kept out of the quick tools on purpose.

`verify_edit.py`, `probe_kit.py` and `removal_diagnose.py` run in seconds and load nothing. These
each load a multi-gigabyte model, so they live here where that cost is visible, and each names what
question it exists to answer.

    --leak        Did the removal change anything outside the mask? Loads FLUX to trace the
                  composite, because the answer differs depending on whether the model returned the
                  original or the composite chose it, and those look identical in the output.

    --prompt      Does the prompt change the result? A/B on the same crop with one model load.
                  MEASURED ANSWER ON THIS PROJECT: no. Four prompts on a thin mask all gave 0.0%,
                  including one that reliably works on a thick mask. Run this to re-confirm on a new
                  photo, not because it is expected to help.

    --engine      Which engine is better here? Renders both outputs side by side. Measured on the
                  beach photo: FLUX 4.3% repainted and good; SD1.5 59.2% and visibly worse - a grey
                  slab where the bag was, and her shoulder deleted.

Every one of these writes images. The numbers are not the deliverable.

Usage:
    venv\\Scripts\\python.exe scripts\\diagnostics.py --leak photo.jpg --mask mask.png --result out.png
    venv\\Scripts\\python.exe scripts\\diagnostics.py --prompt photo.jpg --mask mask.png
    venv\\Scripts\\python.exe scripts\\diagnostics.py --engine photo.jpg --mask mask.png --out temp/engines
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
sys.path.insert(0, str(ROOT))


def _work(photo: Path, mask: Path | None, size=(768, 1024)):
    src = Image.open(photo).convert("RGB")
    work = src.resize(size, Image.LANCZOS)
    m = (Image.open(mask).convert("L").resize(size, Image.NEAREST) if mask
         else Image.new("L", size, 0))
    return src, work, m


def _crop(pipe, work: Image.Image, keep: Image.Image):
    """The crop the engine gets, at the magnification it gets it at."""
    side = max(work.size)
    x0, y0, x1, y1 = pipe.mask_processor.get_crop_region(keep, *work.size, pad=side // 24)
    cw, ch = x1 - x0, y1 - y0
    sc = side / max(cw, ch)
    rw, rh = max(8, int(cw * sc) // 8 * 8), max(8, int(ch * sc) // 8 * 8)
    return (x0, y0, x1, y1), work.crop((x0, y0, x1, y1)).resize((rw, rh), Image.LANCZOS), \
        keep.crop((x0, y0, x1, y1)).resize((rw, rh), Image.BILINEAR)


def leak(photo: Path, mask: Path, result: Path, out: Path) -> None:
    """Model-returned-original, or composite-chose-original? They look the same in the output."""
    from change_clothes import PROTECT, keep_unchanged, segment

    src, work, _ = _work(photo, mask)
    res = Image.open(result).convert("RGB").resize(src.size, Image.LANCZOS)
    m = np.asarray(Image.open(mask).convert("L").resize(src.size, Image.NEAREST)) > 127
    same = np.abs(np.asarray(res, np.int16) - np.asarray(src, np.int16)).max(2) <= 8
    ident = int((same & m).sum())
    print(f"of the mask's {int(m.sum()):,} px, {ident:,} came back byte-identical to the original")
    if not ident:
        print("nothing was reverted")
        return
    labels = segment(work, "cuda")
    prot = np.isin(labels, sorted(PROTECT))
    pf = np.asarray(Image.fromarray((prot * 255).astype(np.uint8)).resize(src.size, Image.NEAREST)) > 127
    skf = np.asarray(Image.fromarray(((same & m) * 255).astype(np.uint8)).resize(src.size, Image.NEAREST)) > 127
    print(f"  {int((skf & pf).sum()):,} of them sit on PROTECTED labels (hat/hair/sunglasses/face)")
    print("  Hair is in PROTECT, so a mask that runs through hair is written by the model and then")
    print("  put straight back. That is why a strap through hair cannot be removed and has to be")
    print("  subtracted from the mask instead - see seed_mask() in remove_object.py.")
    unprot = int((skf & ~pf).sum())
    print(f"  the remaining {unprot:,} are on unprotected pixels: the model returned the original,")
    print("  which is what a mask too thin to repaint looks like. Check thickness, not the prompt.")
    out.mkdir(parents=True, exist_ok=True)
    ov = src.copy()
    ov.paste((255, 40, 40), (0, 0), Image.fromarray(((same & m) * 255).astype(np.uint8)))
    ov.save(out / "leak_reverted.png")
    print(f"  wrote {out / 'leak_reverted.png'} (red = reverted to the original)")


def prompt_ab(photo: Path, mask: Path, out: Path) -> None:
    """Does the prompt matter? One model load; every embedding encoded in a single call.

    Calling load_flux once per prompt re-loads 16 GB each time and dies with MemoryError. That is not
    theoretical - it happened twice here.
    """
    from change_clothes import FLUX_INPAINT, load_flux

    prompts = [
        "a bright red wooden barn",                        # control: works on a THICK mask
        "her bare shoulder and upper arm, natural skin, the beach behind her",
        "empty beach, wet sand, sea, nothing there",
    ]
    src, work, m = _work(photo, mask)
    side = max(work.size)
    keep = ImageChops.lighter(m.filter(ImageFilter.GaussianBlur(side / 64)), m)
    pipe, embeds = load_flux(FLUX_INPAINT, prompts, "cuda")
    try:
        box, crop, mcrop = _crop(pipe, work, keep)
        soft = pipe.mask_processor.blur(mcrop, 12)
        inside = np.asarray(mcrop) > 127
        ca = np.asarray(crop, np.int16)
        print(f"crop {crop.size}, {int(inside.sum()):,} mask px reach the model\n")
        import torch

        panels = [("input crop (object still there)", crop)]
        for p in prompts:
            o = pipe(image=crop, mask_image=soft, prompt_embeds=embeds[p].to("cuda"), strength=1.0,
                     generator=torch.Generator(device="cpu").manual_seed(1446785920)).images[0]
            d = np.abs(ca - np.asarray(o.resize(crop.size, Image.LANCZOS), np.int16)).max(2)
            print(f"  changed>32 in mask: {(d[inside] > 32).mean():6.1%}   {p[:48]}")
            panels.append((p[:40], o))
            del o, d
            gc.collect()
            torch.cuda.empty_cache()
        if all(True for _ in panels):
            print("\nif these are all ~0%, the prompt is NOT the lever. Check mask thickness.")
        out.mkdir(parents=True, exist_ok=True)
        w = 300
        s = Image.new("RGB", (w * len(panels) + 8 * (len(panels) - 1), int(w * crop.size[1] / crop.size[0]) + 24),
                      (250, 249, 246))
        dr = ImageDraw.Draw(s)
        for i, (cap, im) in enumerate(panels):
            x = i * (w + 8)
            s.paste(im.resize((w, int(im.size[1] * (w / im.size[0]))), Image.LANCZOS), (x, 22))
            dr.text((x + 3, 5), cap[:40], fill=(20, 20, 24))
        s.save(out / "prompt_ab.png")
        print(f"  wrote {out / 'prompt_ab.png'}")
    finally:
        del pipe, embeds
        gc.collect()
        try:
            import torch

            torch.cuda.empty_cache()
        except Exception:
            pass


def engines(photo: Path, mask: Path, out: Path) -> None:
    """Run both engines on the same mask and put the results side by side.

    Render this rather than reading the percentages: on the beach photo SD1.5 repainted 14x more of
    the mask than FLUX and was obviously worse.
    """
    import subprocess

    src = Image.open(photo).convert("RGB")
    results: list[tuple[str, Path]] = []
    for eng in ("flux", "sd15"):
        d = out / eng
        d.mkdir(parents=True, exist_ok=True)
        cmd = [sys.executable, str(ROOT / "scripts" / "remove_object.py"), str(photo), "bag",
               "--mask", str(mask), "--num", "1", "--seed", "1446785920",
               "--engine", eng, "--out", str(d)]
        r = subprocess.run(cmd, capture_output=True, text=True, errors="replace")
        made = sorted(d.glob(f"*_nobag_*.png"))
        if not made:
            print(f"  {eng}: no output (rc={r.returncode})\n{(r.stdout or '')[-400:]}")
            continue
        results.append((eng, made[0]))

    W, H = src.size
    m = np.asarray(Image.open(mask).convert("L").resize((W, H), Image.NEAREST)) > 127
    base = np.asarray(src, np.int16)
    panels = [("original", src)]
    for eng, p in results:
        o = np.asarray(Image.open(p).convert("RGB").resize((W, H), Image.LANCZOS), np.int16)
        d = np.abs(o - base).max(2)
        frac = float((m & (d > 32)).sum()) / max(1, int(m.sum()))
        print(f"  {eng:6} repainted {frac:6.1%}  <- high is not good, look at it")
        panels.append((f"{eng}  ({frac:.0%} repainted)", Image.open(p).convert("RGB")))
    if not panels or len(panels) == 1:
        print("  neither engine produced a result")
        return
    w = 420
    s = Image.new("RGB", (w * len(panels) + 8 * (len(panels) - 1),
                          max(int(w * im.size[1] / im.size[0]) for _, im in panels) + 24),
                  (250, 249, 246))
    dr = ImageDraw.Draw(s)
    for i, (cap, im) in enumerate(panels):
        x = i * (w + 8)
        s.paste(im.resize((w, int(im.size[1] * (w / im.size[0]))), Image.LANCZOS), (x, 22))
        dr.text((x + 3, 5), cap[:46], fill=(20, 20, 24))
    s.save(out / "engines.png")
    print(f"  wrote {out / 'engines.png'}")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("photo", type=Path)
    ap.add_argument("--mask", type=Path, default=None)
    ap.add_argument("--result", type=Path, default=None)
    ap.add_argument("--leak", action="store_true")
    ap.add_argument("--prompt", action="store_true", help="loads FLUX (~2 min)")
    ap.add_argument("--engine", action="store_true", help="runs both engines (~30s each)")
    ap.add_argument("--out", type=Path, default=ROOT / "temp" / "diagnostics")
    a = ap.parse_args()
    if not a.photo.is_file():
        raise SystemExit(f"no photo at {a.photo}")
    if (a.leak or a.prompt or a.engine) and a.mask is None:
        raise SystemExit("these all need --mask")
    a.out.mkdir(parents=True, exist_ok=True)
    did = False
    if a.leak:
        if not a.result or not a.result.is_file():
            raise SystemExit("--leak also needs --result")
        print("[leak] why the pixels reverted")
        leak(a.photo, a.mask, a.result, a.out)
        did = True
    if a.prompt:
        print("\n[prompt] does the wording matter?")
        prompt_ab(a.photo, a.mask, a.out)
        did = True
    if a.engine:
        print("\n[engine] which is better here?")
        engines(a.photo, a.mask, a.out)
        did = True
    if not did:
        ap.print_help()
    return 0


if __name__ == "__main__":
    sys.exit(main())