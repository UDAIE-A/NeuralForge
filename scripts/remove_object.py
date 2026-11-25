"""Remove an object from a photo: inpaint over it, keep everything else pixel-identical.

    venv/Scripts/python.exe scripts/remove_object.py photo.jpg bag
    venv/Scripts/python.exe scripts/remove_object.py photo.jpg bag --mask-brush
    venv/Scripts/python.exe scripts/remove_object.py photo.jpg bag --mask my-brush.png

This is `change_clothes.py` pointed at the wrong job. The machinery is the same and it is the
same machinery that works: the same inpainting engines, the same crop-to-the-region so the target
gets the full pixel budget, the same outward-only feather, the same grain matching, and the same
`keep_unchanged()` composite that guarantees every pixel outside the mask is the original file's
byte-for-byte. What differs is the intent, and three things follow from it.

**What is protected inverts.** Changing clothes protects skin because skin must survive the edit.
Removing a bag has to repaint skin - the strap lies across a bare shoulder, and the shoulder is
what has to be generated underneath it. So the face and hair are protected, and the skin the
object covered is explicitly unprotected. Passing `--parts upper` to `change_clothes.py` gets this
backwards, which is why this is a separate entry point rather than a flag.

**The mask is a starting point, not the answer.** SegFormer finds label 16, `bag`, but on a canvas
tote the thin strap is patchy and the body of the bag is largely missed: measured on one beach
photo it returned 1,451 px, 0.33% of the frame, of which 112 of 156 occupied rows were under 12 px
wide - a strap, not a bag. So the detection seeds the mask and `--mask-brush` opens it for
editing, and `--mask <file>` takes a mask you drew yourself. Painting the strap is one gesture;
guessing where a model thinks a strap is, from a class trained on handbags, is not.

**A removal prompt, not a garment prompt.** "a black dress" tells the model what to put there.
Removing something needs the scene that was behind it, and the honest version of that is the
surroundings: bare shoulder, skin, the sea behind. Defaults per object, all overridable.

What it will not do well, stated up front: an object whose shadow falls on skin or fabric leaves
the shadow behind unless you paint it into the mask, and a strap that has pulled the hair or
creased the fabric is asking the model to invent a history it cannot see.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).resolve().parent))
import model_cache  # noqa: E402
from change_clothes import (  # noqa: E402
    FLUX_DIR, FLUX_INPAINT, LABELS, PROTECT, SD15_INPAINT, SDXL_INPAINT, depth_map, edge_map,
    fit_image, keep_unchanged, load_flux, load_pipe, match_grain, segment,
)
from devices import muted, pick_device, quiet  # noqa: E402

quiet()
import torch  # noqa: E402

# Label ids this script knows how to remove, from the segformer clothes label map. Only ids that
# mean "a thing a person is carrying or wearing which is not part of the body" - deliberately not
# the clothing classes, because `change_clothes.py` is better at those and has coverage planning
# behind it.
OBJECTS = {
    "bag": 16, "sunglasses": 3, "hat": 1, "scarf": 17, "belt": 8,
    "watch": 16,            # the parser has no wrist class; a bag is the nearest thing it does see
    "logo": 16,
}

# What should be generated where the object was.
#
# Phrased as the SCENE that fills the hole once the object is gone, naming the surroundings rather
# than the object - a removal prompt that names the thing being removed tends to put it back.
#
# WHAT THIS IS NOT: I previously wrote a long comment here claiming the wording was why a removal
# left the object in place - that a prompt describing what is already in the masked region gives the
# model the easiest possible job. That is disproven. On the same mask, in one process with one model
# load, these gave identical results:
#
#     "a bright red wooden barn"                                  changed 0.0% of the mask
#     "bare shoulder and upper arm, natural skin, the backgr..."   changed 0.0%
#     "her bare shoulder and upper arm, natural skin in dayl..."   changed 0.0%
#     "empty beach, wet sand, sea, nothing there"                 changed 0.0%
#
# The barn wording is the one that reliably works on a LARGE mask (measured: 34.9% of a 14.4%-of-
# frame solid rectangle, 210 px thick). It does nothing here. So the prompt is not the lever; the
# mask's size is. See `mask_thickness_note()` below, which measures it and says so at run time
# instead of leaving it as folklore.
FILL = {
    "bag": "her bare shoulder and upper arm, natural skin in daylight, "
           "the beach and shallow sea continuing behind her",
    "sunglasses": "her eyes and the bridge of her nose, bare skin, her eyebrows",
    "hat": "the top of her head, her hair and her forehead",
    "scarf": "her neck and shoulders, bare skin",
    "belt": "her waist and the same fabric either side of it",
    "watch": "her wrist and forearm, bare skin",
    "logo": "plain even fabric of the same weave, unprinted",
}

# The mask feature size below which the inpainter stops repainting, measured rather than guessed.
#
# FLUX encodes the masked crop at 1/8 scale, so a mask W px wide in the working image is ~W/8 latent
# pixels. The model generates coherent content across a masked region; give it a handful of latent
# pixels and it has nothing to reconstruct from and falls back on the surrounding context, which is
# the beach it can already see. Measured on the 1440x1920 beach photo with a correct SAM mask:
#
#     the bag mask   2.8% of frame, 4 components, max 35 px thick, mean 10 px -> 0.0% repainted
#     a solid rect  14.4% of frame, 1 component, 210 px thick               -> 34.9% repainted
#
# Under ~60 px in the working image (about 8 latent px) expect the object to survive. The remedies
# are a bigger --res, or a mask grown well past the object's edges.
MIN_INPAINT_THICKNESS = 60

# The label map from the last `seed_mask()` call, so the strap widening can subtract hair without
# paying for a second segmentation pass.
_LAST_LABELS: np.ndarray | None = None

NEGATIVE_REMOVE = ("bag, handbag, tote, purse, strap, bag strap, satchel, backpack, "
                   "text, letters, watermark, logo, print, pattern, artefact, deformed, "
                   "extra limb, blurry, low quality")


def seed_mask(img: Image.Image, object_name: str, device: str, grow: int) -> tuple[Image.Image, dict]:
    """The object's label mask, dilated, with an honest report of what was found."""
    import cv2

    from change_clothes import segment

    label_id = OBJECTS.get(object_name)
    if label_id is None:
        raise SystemExit(f"don't know how to remove {object_name!r}; known: {', '.join(OBJECTS)}")
    labels = segment(img, device)
    global _LAST_LABELS
    _LAST_LABELS = labels
    m = (labels == label_id).astype(np.uint8) * 255
    info = {"pixels": int((m > 0).sum()), "label": label_id,
            "label_name": LABELS.get(label_id, "?")}
    if not m.any():
        info["found"] = False
        return Image.fromarray(m), info
    info["found"] = True
    ys, xs = np.nonzero(m)
    info.update(bbox=[int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())],
                rows=len(np.unique(ys)))
    per_row = np.bincount(ys, minlength=labels.shape[0])
    thin = int((per_row[per_row > 0] < 12).sum())
    info["thin_rows"] = thin
    # Dilate generously. A strap is a few pixels wide and the inpainter needs context either side
    # of it to reconstruct what is behind; the feather and keep_unchanged() both pull the result
    # back to the original outside the mask, so over-dilating costs texture, not correctness.
    if grow > 0:
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * grow + 1, 2 * grow + 1))
        m = cv2.dilate(m, k)
    info["after_grow"] = int((m > 0).sum())

    if info["thin_rows"] > 4:
        # A strap a few pixels wide is where detection is weakest and where inpainting needs the
        # most room: the model has to invent a shoulder edge from almost no context. Widen the thin
        # rows a long way and leave the solid body of the object alone, so the strap gets room
        # without the bag body swallowing her hip.
        raw = (labels == label_id)
        ys = np.nonzero(raw.any(1))[0]
        width = np.array([int(raw[y].sum()) for y in ys])
        strap_rows = np.zeros(raw.shape[0], bool)
        strap_rows[ys[width < max(16, int(np.percentile(width, 60)))]] = True
        wide = max(24, grow * 3)
        k_strap = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * wide + 1,) * 2)
        k_body = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * grow + 1,) * 2)
        m = np.zeros(raw.shape, np.uint8)
        m[strap_rows] = cv2.dilate(raw[strap_rows].astype(np.uint8), k_strap)
        m[~strap_rows] = cv2.dilate(raw[~strap_rows].astype(np.uint8), k_body)

        # Never let the widened band swallow hair. It runs down the side of the head, and hair is
        # in PROTECT, so those pixels would be written by the model and then put straight back -
        # leaving the strap un-removed with a seam down it. Subtracting hair is the difference
        # between a clean removal and a worse result than doing nothing.
        hair = labels == 2
        if hair.any():
            widened = m.astype(bool)
            m = (widened & ~hair).astype(np.uint8) * 255
            info["hair_kept_back"] = int(widened.sum() - (widened & ~hair).sum())
        info["strap_widened"] = True
        info["after_grow"] = int((m > 0).sum())
        note = (f"  kept {info['hair_kept_back']} px of hair out of the mask (protected in the "
                f"composite, so dilating into it would undo the removal)" if hair.any() else "")
        print(f"  {int(strap_rows.sum())} strap rows widened by {wide}px, bag body by {grow}px: "
              f"a few pixels of strap give the inpainter almost nothing to work from{note}")
    return Image.fromarray(m), info


def mask_thickness_note(mask: Image.Image) -> str:
    """How thick is the mask, and is that enough for the inpainter to have anything to work with?

    The single most useful thing to know when a removal leaves the object in place. Measured on the
    beach photo: the correct bag mask is at most 35 px thick at 768x1024 and FLUX repainted 0.0% of
    it; a 210 px-thick rectangle of the same photo got 34.9% repainted. Same model, same code path,
    same prompt style - only the thickness differed. FLUX encodes at 1/8, so a mask 35 px wide is
    about 4 latent pixels across and there is no room to synthesise anything coherent.

    Returns a line to print, or "" if the mask is comfortably thick. Loud by design: the alternative
    is a run that looks fine, costs a diffusion pass, and changes nothing.
    """
    import cv2

    on = (np.asarray(mask) > 127).astype(np.uint8)
    if not on.any():
        return ""
    dist = cv2.distanceTransform(on, cv2.DIST_L2, 5)
    thick = float(dist.max())
    n, _, stats, _ = cv2.connectedComponentsWithStats(on, 8)
    side = max(mask.size)
    latent = thick / 8.0
    if thick >= MIN_INPAINT_THICKNESS:
        return (f"mask: {n - 1} piece(s), thickest {thick:.0f}px at {side}px wide "
                f"({latent:.0f} latent px) - enough for the inpainter to work with")
    return (f"  ^ WARNING: the mask is only {thick:.0f}px thick at {side}px wide, about "
            f"{latent:.0f} latent pixels after FLUX's 1/8 encoding, and it has {n - 1} piece(s). "
            f"A mask this thin is very likely to come back UNCHANGED: measured on this project, a "
            f"correct 35px-thick bag mask had 0.0% of it repainted, while a 210px-thick rectangle "
            f"had 34.9% repainted. The prompt is not the problem - try a higher --res, or grow the "
            f"mask well past the object's edges so there is context to reconstruct from.")


def load_or_make_mask(args, img: Image.Image, device: str) -> tuple[Image.Image, dict]:
    """The mask to inpaint through, from --mask, or from --mask-brush, or from the detector."""
    if args.mask:
        p = Path(args.mask)
        if not p.exists():
            raise SystemExit(f"no mask at {p}")
        m = Image.open(p).convert("L")
        if m.size != img.size:
            m = m.resize(img.size, Image.NEAREST)
        arr = np.asarray(m)
        info = {"source": str(p), "pixels": int((arr > 127).sum()),
                "fraction": round(float((arr > 127).mean()), 4)}
        print(f"mask: {info['pixels']} px ({info['fraction']:.2%}) from {p.name}")
        return m, info

    m, info = seed_mask(img, args.object, device, args.grow)
    if not info["found"]:
        raise SystemExit(
            f"the parser found no {LABELS.get(info['label'], args.object)} in this photo.\n"
            f"That is expected for a thin strap - the label map was trained on handbags.\n"
            f"Draw the mask instead:  --mask-brush")
    print(f"found {info['label_name']}: {info['pixels']} px over {info['rows']} rows, "
          f"{info['thin_rows']} of them under 12 px wide (a strap rather than a solid body)")
    if info["thin_rows"] > info["rows"] * 0.5:
        print("  ^ mostly strap, so this is a partial mask. Use --mask-brush to finish it.")

    if args.mask_brush:
        out = Path(args.out) / f"{img_path_stem(args.image)}_mask.png"
        m = brush_session(m, img, out)
        arr = np.asarray(m)
        info.update(brushed=True, pixels=int((arr > 127).sum()),
                    fraction=round(float((arr > 127).mean()), 4))
        print(f"after brushing: {info['pixels']} px ({info['fraction']:.2%}) -> {out}")
    return m, info


def img_path_stem(p: str | Path) -> str:
    return Path(p).stem


def brush_session(mask: Image.Image, img: Image.Image, out: Path) -> Image.Image:
    """Save the mask, tell the user how to paint it, and re-read it when they are done.

    Deliberately not a canvas widget: this runs from the CLI, and a browser canvas needs a server
    and a websocket for something that is one rectangle of paint. The file is the interface - open
    it in any editor, or use the Studio's mask preview next to it.
    """
    out.parent.mkdir(parents=True, exist_ok=True)
    scale = 1024 / max(img.size)
    side = Image.blend(img.convert("RGB").resize((int(img.size[0] * scale),
                                                  int(img.size[1] * scale))), Image.new("RGB", img.size, "red"), 0.45)
    preview = Image.blend(side, Image.new("RGB", side.size, "red"), 0.0)
    m = mask.resize(img.size, Image.NEAREST)
    preview.paste((255, 40, 40), (0, 0), m)
    preview_path = out.with_name(out.stem + "_preview.png")
    preview.save(preview_path)
    print(f"\n  Wrote {out}  (white = repaint) and {preview_path}  (the red is what will change)")
    print("  Paint the rest of the bag into the white area and save, then press Enter here.")
    try:
        input()
    except EOFError:
        print("  (no terminal - continuing with the mask as written)")
    return Image.open(out).convert("L")


def run(args) -> None:
    import cv2  # noqa: F401  (imported for the same reason change_clothes does: cv2 is heavy)

    src = Image.open(args.image).convert("RGB")
    img = fit_image(src, args.res)
    args.out.mkdir(parents=True, exist_ok=True)

    device = pick_device(args.device, args.gpu_max_used, "object masks")
    mask, info = load_or_make_mask(args, img, device)
    # Resize to the image BEFORE anything downstream reads it, and remember which is which. The
    # seed mask is built at the working size and `img` is the working image, so they agree - but
    # the saved file and the composite are at the original photo's size, and mixing the two is how
    # a run finishes successfully having changed nothing at all.
    mask = mask.resize(img.size, Image.NEAREST)
    if mask.mode != "L":
        mask = mask.convert("L")
    assert mask.size == img.size, f"mask {mask.size} and image {img.size} must agree here"
    # Sanity-check that the mask is actually where it should be, before a 4 GB model loads.
    # A mask of the wrong shape here produces a confident, useless result rather than an error,
    # which is the failure mode that cost an hour: a plausible-looking removal of the wrong
    # object. Cheap to check, and it fails loudly.
    frac = float((np.asarray(mask) > 127).mean())
    if frac <= 0:
        raise SystemExit(f"the mask is empty at {mask.size} - nothing would be removed")
    print(f"mask: {mask.size} {mask.mode}, {frac:.2%} of the frame")
    side = max(img.size)
    ys, xs = np.nonzero(np.asarray(mask) > 127)
    print(f"  rows {ys.min()}-{ys.max()}, cols {xs.min()}-{xs.max()} "
          f"({ys.min() / side:.0%}-{ys.max() / side:.0%} down, "
          f"{xs.min() / side:.0%}-{xs.max() / side:.0%} across)")

    # Segmentation is cheap and runs anywhere; inpainting a 4 GB model on CPU is not. Checking
    # here turns "MemoryError: state_dict" from a traceback deep in diffusers into one line that
    # says what to do, which matters because --device cpu looks like a way to be safe.
    gen_device = pick_device(args.device, args.gpu_max_used, "generation")
    if gen_device == "cpu":
        raise SystemExit(
            "the mask is built and saved, but the inpainting model will not fit in RAM on the CPU.\n"
            f"  the mask is at {(args.out / (img_path_stem(args.image) + '_mask.png'))}\n"
            "  paint it, then re-run with --device cuda (or drop --device to let it choose)")
    mask.save(args.out / f"{img_path_stem(args.image)}_mask.png")

    note = mask_thickness_note(mask)
    if note:
        print(note)

    area = float((np.asarray(mask) > 127).mean())
    if area <= 0:
        raise SystemExit("the mask is empty - nothing to remove")
    print(f"mask covers {area:.2%} of the frame")
    if area > 0.35:
        print("  ^ that is a lot of the image. Removing this much has to invent most of the "
              "picture; expect it to change more than the object.")

    # A mask that reaches the face is going to fight the face protection in the composite: those
    # pixels get written by the model and then put straight back, which leaves a seam rather than
    # a removal. Measured on this photo, grow=28 reached the jaw. Say so rather than let it fail
    # quietly - the fix is a smaller --grow or a brush, both cheaper than a re-run.
    ys = np.nonzero(np.asarray(mask) > 127)[0]
    if len(ys):
        top = ys.min() / mask.size[1]
        if top < 0.25:
            print(f"  ^ the mask starts {top:.0%} down the frame, which is face height. That "
                  f"region is protected in the composite, so it will come back unchanged and leave "
                  f"a seam. Try --grow 6, or brush the mask to stop below the jaw.")

    engine = args.engine or ("flux" if (FLUX_DIR / "model_index.json").exists() else "sd15")
    flux = engine == "flux"
    text = args.fill or FILL.get(args.object, "the background behind it, natural and consistent")

    # The face is protected; the skin the object covered is not. Segment BEFORE loading FLUX so
    # SegFormer does not compete with FLUX for 12 GB VRAM.
    keep = np.isin(segment(img, device), sorted(PROTECT))

    from change_clothes import DEFAULTS, load_flux, load_pipe

    if flux:
        model_cache.drop_except(lambda k: k[0] == "flux")
        # `load_flux` returns (pipe, embeds) - the embeds are keyed by the prompt string, which is
        # why the prompt has to be built before the call and not passed again later.
        pipe, flux_embeds = load_flux(args.model or FLUX_INPAINT, [text], gen_device)
    else:
        model_cache.drop_except(lambda k: k[0] != "flux")
        model_id = args.model or (SDXL_INPAINT if args.sdxl else SD15_INPAINT)
        control = not args.no_control and not args.sdxl
        pipe = model_cache.get(("inpaint", str(model_id), args.sdxl, control, gen_device),
                               lambda: load_pipe(model_id, args.sdxl, control, gen_device))
    control = (not flux) and (not args.no_control) and (not args.sdxl)
    if control:
        pipe.enable_attention_slicing() if hasattr(pipe, "enable_attention_slicing") else None

    guides: dict = {}
    if control:
        guides[img.size] = [depth_map(img, np.asarray(mask) > 127, gen_device),
                            edge_map(img, np.asarray(mask) > 127)]

    def feather(m: Image.Image, side: int) -> Image.Image:
        from PIL import ImageChops, ImageFilter
        return ImageChops.lighter(m.filter(ImageFilter.GaussianBlur(side / 64)), m)

    # The mask the user painted, and the softened version, are two different things and conflating
    # them is why a removal can silently leave most of the object behind.
    #
    # `pipe.mask_processor.blur(mask, blur_factor=side // 64)` is a wide Gaussian plus a binarise,
    # and it is meant for the pipeline's `mask_image` input. It is NOT usable as the composite's
    # alpha, because anything thinner than the kernel falls below the threshold and comes back
    # transparent - which reads as "leave the original here". Measured on this beach photo at
    # 768x1024 with blur_factor=16: 8,787 mask px in, 3,589 px out. 59% of the bag - the whole
    # bag body, which is a strap-thickness edge-to-edge - was erased from the mask before the
    # diffusion model was asked for anything, and the composite then faithfully preserved the
    # original in exactly those places. Three different seeds all gave the same 32% repainted,
    # which is what a deterministic upstream loss looks like.
    #
    # So: `soft` goes to the pipeline only. The composite gets `keep_mask`, which is the hard mask
    # feathered with the same `lighter` trick change_clothes.py uses - blurred at the edges for a
    # seamless join, fully opaque everywhere the user actually marked.
    hard = np.asarray(mask) > 127
    keep_mask = feather(mask, side)          # opaque inside what was marked, soft at its border

    seed = args.seed if args.seed is not None else int(torch.seed() % 2**31)
    for i in range(args.num):
        t0 = time.time()
        side = max(img.size)
        # The crop must contain the whole mask, or part of the object is never sent to the model.
        x0, y0, x1, y1 = pipe.mask_processor.get_crop_region(keep_mask, *img.size, pad=side // 24)
        cw, ch = x1 - x0, y1 - y0
        scale = side / max(cw, ch)
        mult = 16 if flux else 8  # FLUX.2 latents are 16-px aligned
        rw, rh = max(mult, int(cw * scale) // mult * mult), max(mult, int(ch * scale) // mult * mult)
        crop = img.crop((x0, y0, x1, y1)).resize((rw, rh), Image.LANCZOS)
        # TWO masks from one source, and mixing them up is what removed nothing.
        #
        #   mcrop   the COMPOSITE's alpha. Hard-edged where the user marked, so every marked pixel
        #           is actually repainted. Feeding this a Gaussian-blurred mask is what left the bag
        #           behind: blur_factor = side//64 is 16 px at 768x1024, and a mask that is only
        #           a few px wider than its blur falls below 127 in the middle of the object, so the
        #           composite read "no change wanted here" and kept the original bag.
        #   soft_in the pipeline's `mask_image`. Blurred AFTER the crop is magnified to (rw, rh),
        #           exactly as change_clothes.py does it, so the blur is relative to the working
        #           pixels rather than to a downscaled photo.
        #
        # Order matters: blurring the full-size mask first and cropping after (what this did until
        # now) measures the blur against a 1024px frame, where a strap is a couple of px.
        mcrop = keep_mask.crop((x0, y0, x1, y1)).resize((rw, rh), Image.BILINEAR)
        soft_in = pipe.mask_processor.blur(mcrop, blur_factor=max(4, max(rw, rh) // 64))
        # FLUX takes `prompt_embeds` and has no `negative_prompt` argument at all - passing one
        # raises - so NEGATIVE_REMOVE only ever reached SD1.5, and the object words in it
        # ("bag, handbag, tote, strap") had no effect on this path, which is the default engine.
        # It cannot be fixed by passing the argument.
        extra = ({"prompt_embeds": flux_embeds[text].to(gen_device)} if flux else
                 {"prompt": f"{text}, photorealistic, natural lighting",
                  "negative_prompt": NEGATIVE_REMOVE})
        if control:
            extra.update(control_image=[g.crop((x0, y0, x1, y1)).resize((rw, rh), Image.BILINEAR)
                                        for g in guides[img.size]],
                         controlnet_conditioning_scale=[args.depth_scale, args.edge_scale])
        out = pipe(image=crop, mask_image=soft_in, **extra,
                   callback_on_step_end=model_cache.cancel_callback,
                   width=rw, height=rh, num_inference_steps=args.steps,
                   guidance_scale=args.guidance,
                   generator=torch.Generator(device="cpu").manual_seed(seed),
                   strength=1.0).images[0]
        model_cache.check_cancel()
        result = img.copy()
        box = (x0, y0, x1, y1)
        # Composite at the WORKING size - all three of out, crop and mcrop are (rw, rh) - and only
        # then resize to the crop's original (cw, ch). Compositing after one of them has been
        # resized is a one-line mistake and PIL reports it as "images do not match" with no hint
        # which pair; change_clothes.py does it in this order for that reason.
        # The pipeline may return a differently SIZED image than the crop it was handed, for two
        # separate reasons, and both are handled by resizing the composite back to (cw, ch) rather
        # than by refusing:
        #
        #   * stride rounding - FLUX rounds height down to a multiple of 16 (VAE stride) while the
        #     crop here is rounded to a multiple of 8, so a 1016px region comes back 1008.
        #   * its own area cap - the pipeline rescales anything over 1024*1024 px down to fit, and
        #     keeps the aspect ratio, so a 1440x1920 crop at --res 2048 came back 880x1168. That is
        #     not a rounding, it is a deliberate downscale, and the output is simply a smaller
        #     version of the right picture.
        #
        # Earlier this raised SystemExit on anything that was not a pure stride rounding, which
        # refused --res 2048 outright. Resizing `out` to the crop's size is safe because `out` is
        # the only thing being resampled and it is already generated content at a different scale -
        # the same thing the following .resize((cw, ch)) does. What must never happen is compositing
        # mismatched sizes, hence the explicit resize here rather than letting PIL complain.
        if out.size != crop.size:
            out = out.resize(crop.size, Image.LANCZOS)
        result.paste(Image.composite(out, crop, mcrop).resize((cw, ch), Image.LANCZOS), box)

        # Everything outside the mask is the original, byte for byte. `keep_unchanged` takes a
        # `region` mask, and it broadcasts that against the images it is handed - so the region has
        # to be at the ORIGINAL photo's resolution, not the working one. change_clothes.py resizes
        # it to `background.shape` first for exactly this reason.
        full = result.resize(src.size, Image.LANCZOS)
        soft_full = feather(mask.resize(src.size, Image.BILINEAR), max(src.size))
        region_full = np.asarray(Image.fromarray(keep.astype(np.uint8) * 255)
                                 .resize(src.size, Image.NEAREST)) > 127
        full = Image.composite(full, src, keep_unchanged(full, src, soft_full, region_full))
        up = match_grain(full, src, soft_full, seed)
        final = Image.composite(up, src, keep_unchanged(up, src, soft_full, region_full))
        path = args.out / f"{img_path_stem(args.image)}_no{args.object}_{i}_seed{seed}.png"
        final.save(path)
        print(f"[{i + 1}/{args.num}] {time.time() - t0:.1f}s  seed={seed}  "
              f"{final.size[0]}x{final.size[1]}  -> {path}")
        seed += 1


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("image", type=Path)
    ap.add_argument("object", choices=sorted(OBJECTS), help="what to take out")
    ap.add_argument("--mask", type=Path, default=None,
                    help="use this mask (white = repaint) instead of detecting the object")
    ap.add_argument("--mask-brush", action="store_true",
                    help="write the detected mask out, pause so you can paint the rest of the "
                         "object into it, then read it back")
    ap.add_argument("--fill", default=None,
                    help="what to generate where the object was, as a scene. Defaults per object")
    ap.add_argument("--grow", type=int, default=6,
                    help="dilate the detected bag body by N px; thin strap rows get 3x this. "
                         "Measured on a canvas tote: 6 covers the bag without crossing the jaw, "
                         "12 already reaches the throat. Raise it only with --mask-brush open")
    ap.add_argument("--num", type=int, default=2)
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--engine", choices=["flux", "sd15"], default=None)
    ap.add_argument("--res", type=int, default=1024)
    ap.add_argument("--steps", type=int, default=None)
    ap.add_argument("--guidance", type=float, default=None)
    ap.add_argument("--sdxl", action="store_true")
    ap.add_argument("--model", default=None)
    ap.add_argument("--no-control", action="store_true")
    ap.add_argument("--depth-scale", type=float, default=0.7)
    ap.add_argument("--edge-scale", type=float, default=0.6)
    ap.add_argument("--device", choices=["auto", "cuda", "cpu"], default="auto")
    ap.add_argument("--gpu-max-used", type=float, default=0.8)
    ap.add_argument("--out", type=Path, default=Path("outputs/removed"))
    args = ap.parse_args(argv)

    from change_clothes import DEFAULTS
    for k, v in DEFAULTS["flux" if (FLUX_DIR / "model_index.json").exists() else "sd15"].items():
        if getattr(args, k, None) is None:
            setattr(args, k, v)
    run(args)


if __name__ == "__main__":
    main()
