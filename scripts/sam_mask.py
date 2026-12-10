"""Prompt-driven object masks from SAM 2.1: you click the thing, it comes out as a mask file.

    venv/Scripts/python.exe scripts/sam_mask.py photo.jpg --point 963,1080 --point 1205,1520 \
        --out outputs/masks/photo_mask.png
    venv/Scripts/python.exe scripts/sam_mask.py photo.jpg --box 930,995,1020,1250 --grow 8
    venv/Scripts/python.exe scripts/sam_mask.py photo.jpg --interactive

Then:  venv/Scripts/python.exe scripts/remove_object.py photo.jpg bag
       --mask outputs/masks/photo_mask.png

**Why this exists.** The clothes parser (segformer_b2_clothes) has a `bag` class, and on a canvas
tote it is the wrong tool: measured on one beach photo it returned 1,451 px over 156 rows, 112 of
them under 12 px wide - fragments of the strap, and none of the bag body. Its label map was
trained on fashion and handbag photography and simply does not recognise a plain canvas tote.
SegFormer says what a thing probably is; SAM says exactly which pixels, but only if you tell it
where to look. So the mask has to come from a human hint, not from a fixed classifier.

**Why the mask is checked, and why there is a preview.** A mask that is not on the object is worse
than no mask: the inpainter will faithfully repaint the arm instead of the bag, and it looks
plausible. An earlier hand-painted mask on this photo landed on the hip and the upper arm and
produced a convincing, useless result. So this writes `_mask_preview.png` next to every mask and
prints what fraction of the frame each prompted object covers, how many disconnected pieces it
has, and which crop sizes contributed. A bag is a strap plus a body plus usually a hidden middle:
>= 2 components is normal, 1 component on a bag means part of it is missing.

**How SAM 2.1 prompting works in the version installed here.** The `sam2` package is NOT in this
venv; SAM runs through transformers (`Sam2Model` / `Sam2Processor`, transformers 5.17.0), the same
way `refine_masks.py` does it. Verified signatures:

    Sam2Processor.__call__(images=None, segmentation_maps=None,
                           input_points: list[list[list[list[float]]]] | Tensor | None,
                           input_labels: list[list[list[int]]] | Tensor | None,
                           input_boxes:  list[list[list[float]]] | Tensor | None,
                           original_sizes=None, return_tensors=None, **kwargs) -> BatchEncoding

    Sam2Model.forward(pixel_values=None, input_points=None, input_labels=None, input_boxes=None,
                      input_masks=None, image_embeddings=None, multimask_output=True, ...)

    Sam2Processor.post_process_masks(masks, original_sizes, mask_threshold=0.0, binarize=True, ...)

Four things that are easy to get wrong and are therefore load-bearing here:

  * Nesting depth is validated, not inferred. points are 4 deep `[image][object][point][xy]`,
    labels 3 deep `[image][object][point]`, boxes 3 deep `[image][box][xyxy]`. A 3-deep point
    list raises `ValueError: Input points must be a nested list with 4 levels`.
  * Coordinates are in ORIGINAL PHOTO pixels. `_normalize_tensor_coordinates` divides by
    `original_sizes`, so points must be shifted into crop coordinates yourself if you crop.
  * `forward` raises unless exactly one of `pixel_values` / `image_embeddings` is given
    (`if not ((pixel_values is None) ^ (image_embeddings is None))`), and raises if
    `input_points.shape[1] != input_boxes.shape[1]` when both are passed. So one box per call, and
    boxes cannot be padded across objects - which is why each prompted object here is a separate
    SAM call.
  * `multimask_output=True` returns 3 candidates, and `post_process_masks(..., binarize=False)`
    hands back logits at the ORIGINAL crop size. Thresholding at 0 gives the binary mask.

**Why the scale sweep is over CROPS, not over the photo.** The image processor squashes whatever
it is given to a fixed 1024x1024 square (`size: {height: 1024, width: 1024}`,
`default_to_square: true`). So resizing the photo to longest side 512 / 768 / 1024 / 1536 and
letting the processor squash it changes nothing about where SAM puts the boundary - measured on
this photo, the same strap prompt returned a bounding box of (656,968,1012,1230),
(655,970,1012,1228), (654,969,1012,1228) and (655,970,1015,1240) at those four pre-resizes.
The only knob that changes how many pixels wide a strap is in SAM's input is the CROP, because a
side-S crop is squashed to 1024x1024 and so arrives magnified by 1024/S. That is the axis this
sweeps, and it is why a thin low-contrast strap gets a second chance at a scale where it is
50-odd pixels wide instead of 14.

**Measured on this photo** (1440x1920, a canvas tote with a strap over her right shoulder at
x 947-1015 and a bag body at her hip at x 1139-1249). One combined full-frame prompt for both
points returned 23,278 px in 28 disconnected pieces, spilling off the strap onto her white shirt;
two per-object prompts in their own crops returned 4,770 px / 4 pieces for the strap and
15,312 px / **1** piece for the bag body. Per-object is the whole point of this module.

SAM 2.1 (facebook/sam2.1-hiera-large) is Apache-2.0.
"""

from __future__ import annotations

import argparse
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parent.parent
SAM_MODEL = ROOT / "checkpoints" / "sam2.1-large"

sys.path.insert(0, str(Path(__file__).resolve().parent))

# Crop side lengths in photo pixels. Each is squashed to SAM's 1024x1024 input, so the magnification
# SAM sees is 1024/side: 384 -> 2.67x, 640 -> 1.60x, 1024 -> 1.00x. Measured on this photo the strap
# over her shoulder is tightest at 384-640 (3.9-5.9k px, 4 pieces) and the bag body at her hip is
# best at 640 (15,312 px in ONE connected piece; at 384 it comes back as 8-17 specks, because the
# bag's fold and her arm chop it up at that magnification). Union across the three is the default
# because a slightly generous mask costs inpainting texture but not correctness - remove_object.py
# dilates its own strap mask by 3x `grow` for exactly this reason.
DEFAULT_SCALES = (384, 640, 1024)

# A candidate covering more of the frame than this is not this object: on the strap prompt SAM
# offers a mask[1] that is the whole person plus 23% of the sea. It is rejected and reported
# rather than silently unioned in, because a union cannot be undone after the fact.
MAX_FRACTION = 0.25

# How closely a wider crop's chosen candidate has to resemble what the tighter crops found before
# it is allowed to contribute. Measured on this photo: the 1024 px crop around the strap point has
# a best-candidate IoU of 0.72 against the 384 px strap mask (so it is the same object, just
# coarser) and 0.03 for the whole-person candidate (which would repaint her). 0.35 sits in the gap.
MIN_AGREEMENT = 0.35


# --------------------------------------------------------------------------- result types
@dataclass
class ScaleRun:
    """What one crop size produced for one prompted object."""

    side: int
    mask_index: int = -1
    iou: float = 0.0
    pixels: int = 0
    components: int = 0
    bbox: tuple[int, int, int, int] | None = None
    rejected: str | None = None
    new_pixels: int = 0          # pixels this scale added that no earlier scale had
    agreement: float | None = None   # IoU against the tighter crops, when there were any

    @property
    def magnification(self) -> float:
        """How much SAM's 1024x1024 input magnifies a crop of this size."""
        return 1024.0 / self.side


@dataclass
class ObjectMask:
    """One prompted object: the prompt, its mask at full photo resolution, and its provenance."""

    name: str
    points: list[tuple[int, int]]
    labels: list[int]
    box: tuple[int, int, int, int] | None
    mask: np.ndarray                                  # bool (H, W) at the photo's resolution
    scales: list[ScaleRun] = field(default_factory=list)

    @property
    def pixels(self) -> int:
        return int(self.mask.sum())

    def bbox(self) -> tuple[int, int, int, int] | None:
        return mask_box(self.mask)

    def n_components(self) -> int:
        return components(self.mask)

    def areas(self) -> list[int]:
        return component_areas(self.mask)


@dataclass
class SamMasks:
    """`sam_mask()`'s return value: the unioned mask plus the per-object detail behind it."""

    mask: np.ndarray                                  # uint8 0/255, (H, W) at the photo's size
    objects: list[ObjectMask]
    size: tuple[int, int]
    seconds: float = 0.0
    dropped: int = 0             # union-level pieces removed by min_component
    dropped_px: int = 0

    def __array__(self, dtype=None):
        """So `np.asarray(result)` works on the mask itself."""
        a = np.asarray(self.mask)
        return a.astype(dtype) if dtype is not None else a

    def as_image(self) -> Image.Image:
        """The mask as the 8-bit greyscale PNG `remove_object.py --mask` reads: white = repaint."""
        return Image.fromarray(self.mask)

    def report(self, log=print) -> None:
        """Per prompted object: pixels, share of frame, bounding box, disconnected pieces, scales.

        The piece SIZES are printed as well as the count, because the count alone cannot tell a
        strap that her hair cut in four (all four matter, none is an error) from one real object
        plus three specks of sky.
        """
        for i, o in enumerate(self.objects, 1):
            n = o.n_components()
            areas = o.areas()
            log(f"object {i} ({o.name}): {o.pixels:,} px, {o.mask.mean():.3%} of frame, "
                f"bbox {o.bbox()}, {n} component{'s' if n != 1 else ''}")
            if n > 1:
                shown = ", ".join(f"{a:,}" for a in areas[:8])
                log(f"  piece sizes: {shown}{', ...' if len(areas) > 8 else ''}")
            if n >= 2:
                log("  ^ more than one piece: for a bag that is expected - strap, body, and "
                    "whatever her hair cuts in half. A single piece on a bag means something is "
                    "missing.")
            elif n == 1:
                log("  ^ a single connected piece. If this is a bag, check the preview: the strap "
                    "and the body are separate objects, so this is probably only one of them.")
            for r in o.scales:
                if r.rejected:
                    log(f"  crop {r.side:5d}px ({r.magnification:.2f}x): REJECTED - {r.rejected}")
                    continue
                agree = ("" if r.agreement is None
                         else f", agrees {r.agreement:.2f} with tighter crops")
                log(f"  crop {r.side:5d}px ({r.magnification:.2f}x): mask[{r.mask_index}] "
                    f"iou {r.iou:.3f}{agree}, {r.pixels:,} px, {r.components} comp, "
                    f"added {r.new_pixels:,} px not seen at the other crops")
        b = as_binary(self.mask) > 0
        px, n = int(b.sum()), components(b)
        log(f"union: {px:,} px ({px / (self.size[0] * self.size[1]):.3%} of "
            f"{self.size[0] * self.size[1]:,} px), {n} component{'s' if n != 1 else ''}, "
            f"{self.seconds:.1f}s")
        if self.dropped:
            log(f"dropped {self.dropped} piece(s) under --min-component ({self.dropped_px:,} px)")


# --------------------------------------------------------------------------- the model
class Sam2:
    """SAM 2.1 through transformers, one prompted crop per call."""

    def __init__(self, device: str, model_dir: Path = SAM_MODEL):
        import torch
        from transformers import Sam2Model, Sam2Processor
        from transformers.utils import logging as hf_logging

        hf_logging.set_verbosity_error()   # the checkpoint is tagged sam2_video; Sam2Model loads it
        hf_logging.disable_progress_bar()  # "Loading weights: 741/741" is 4 lines of nothing
        self.proc = Sam2Processor.from_pretrained(model_dir)
        self.model = Sam2Model.from_pretrained(model_dir).to(device).eval()
        self.device = device
        self.calls = 0
        self._torch = torch

    def segment(self, photo: Image.Image, crop_box, points, labels, box=None
                ) -> tuple[np.ndarray, np.ndarray]:
        """The three candidate masks (logits, at the CROP's resolution) and their IoU scores.

        `points` are in PHOTO coordinates and are shifted into crop coordinates here; `labels` are
        1 for "this is the object" and 0 for "not this". `box` is (x0, y0, x1, y1) in photo
        coordinates, also shifted.

        A prompt with no points must be sent as `input_boxes` alone: the processor measures nesting
        depth by recursing into the first element, so an empty point list comes out 3 deep and
        raises "Input points must be a nested list with 4 levels".
        """
        torch = self._torch
        x0, y0, x1, y1 = crop_box
        crop = photo.crop(crop_box)
        kw = {}
        if points:
            kw["input_points"] = [[[[float(x - x0), float(y - y0)] for x, y in points]]]
            kw["input_labels"] = [[list(labels)]]
        if box is not None:
            kw["input_boxes"] = [[[float(box[0] - x0), float(box[1] - y0),
                                  float(box[2] - x0), float(box[3] - y0)]]]
        if not kw:
            raise ValueError("a SAM prompt needs at least one point or a box")
        inp = self.proc(images=crop, return_tensors="pt", **kw)
        with torch.no_grad():
            out = self.model(**{k: v.to(self.device) for k, v in inp.items()},
                             multimask_output=True)
        logits = self.proc.post_process_masks(out.pred_masks.float().cpu(),
                                              inp["original_sizes"].cpu(),
                                              binarize=False)[0][0].numpy()   # (3, ch, cw)
        self.calls += 1
        return logits, out.iou_scores[0, 0].float().cpu().numpy()


# --------------------------------------------------------------------------- geometry
def as_binary(mask) -> np.ndarray:
    """A uint8 0/1 view of any mask, accepting bool OR a 0/255 image.

    `bool_mask > 127` is silently ALL FALSE - numpy compares bool as the integers 0 and 1, not as
    "set". An ObjectMask.mask is bool, so passing one straight through `> 127` yields an empty
    mask and a preview with nothing tinted on it, which looks like a working preview of nothing.
    """
    a = np.asarray(mask)
    return (a if a.dtype == bool else a > 127).astype(np.uint8)


def mask_box(m: np.ndarray) -> tuple[int, int, int, int] | None:
    ys, xs = np.nonzero(m)
    return None if len(xs) == 0 else (int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max()))


def components(m: np.ndarray) -> int:
    n, _ = cv2.connectedComponents(m.astype(np.uint8))
    return n - 1


def _mask_iou(a: np.ndarray, b: np.ndarray) -> float:
    """Intersection over union of two boolean masks of the same shape."""
    union = int((a | b).sum())
    return float((a & b).sum()) / union if union else 0.0


def crop_for(box, side: int, w: int, h: int) -> tuple[int, int, int, int]:
    """A `side`-px square window centred on `box`, shifted (not shrunk) to stay inside the photo.

    Shifting rather than clamping keeps the magnification honest: a point near an edge still gets
    a `side`-px crop of real pixels, so the 1024/side magnification reported for that scale is
    true. SAM's coordinates are normalised by the real crop size, so nothing downstream cares.
    """
    cx, cy = (box[0] + box[2]) / 2.0, (box[1] + box[3]) / 2.0
    side = int(side)
    x0 = int(round(min(max(cx - side / 2, 0), max(0, w - side))))
    y0 = int(round(min(max(cy - side / 2, 0), max(0, h - side))))
    return (x0, y0, min(w, x0 + side), min(h, y0 + side))


def component_areas(m: np.ndarray) -> list[int]:
    """Area of every disconnected piece, largest first."""
    n, _, stats, _ = cv2.connectedComponentsWithStats(m.astype(np.uint8))
    return sorted((int(stats[i, cv2.CC_STAT_AREA]) for i in range(1, n)), reverse=True)


def drop_small(mask: np.ndarray, min_px: int) -> tuple[np.ndarray, int, int]:
    """Remove pieces smaller than `min_px`. Returns (mask, dropped count, dropped pixels).

    Off by default. A strap chopped into four pieces by her hair is four LEGITIMATE pieces, and
    the smallest of them can be 100 px, so a threshold that tidies one photo's specks will eat a
    real strap segment on the next. It is offered because a few hair strands caught against the
    sky do show up - measured here, a 187 px sliver of her white shirt at (800,1251) - and it is
    the user's call whether to repaint those.
    """
    if min_px <= 0:
        return mask, 0, 0
    n, lab, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8))
    keep_ids = [i for i in range(1, n) if stats[i, cv2.CC_STAT_AREA] >= min_px]
    if len(keep_ids) == n - 1:
        return mask, 0, 0
    keep = np.zeros(mask.shape, bool)
    for i in keep_ids:
        keep |= lab == i
    dropped = int(mask.sum()) - int(keep.sum())
    return keep, n - 1 - len(keep_ids), dropped


def dilate(mask: np.ndarray, px: int) -> np.ndarray:
    if px <= 0:
        return mask
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * px + 1, 2 * px + 1))
    return cv2.dilate(mask.astype(np.uint8), k) > 0


def _groups(points, boxes, labels, negatives
            ) -> list[tuple[str, list[tuple[int, int]], list[int], tuple | None]]:
    """Split the prompts into the objects SAM will be asked about, one call each.

    Each point is its own object by default. That is the point of the module: the strap over her
    shoulder and the bag body at her hip are two objects that one prompt merges into a single
    lump, and measured here, one combined prompt gave 28 disconnected pieces against 4 and 1 for
    the same two objects asked separately. Negatives go to EVERY object - a click on her arm means
    "not her arm" whether you were asking about the strap or the bag.
    """
    negatives = [tuple(map(int, p)) for p in negatives]
    out: list[tuple[str, list[tuple[int, int]], list[int], tuple | None]] = []
    for b in boxes:
        out.append((f"box {tuple(int(v) for v in b)}", list(negatives), [0] * len(negatives),
                    tuple(int(v) for v in b)))
    pts = [tuple(map(int, p)) for p in points]
    if labels is None:
        for p in pts:
            out.append((f"point {p}", [p] + negatives, [1] + [0] * len(negatives), None))
    else:
        if len(labels) != len(pts):
            raise ValueError(f"{len(pts)} points but {len(labels)} labels")
        names = ", ".join(f"{p}{'' if l else ' (neg)'}" for p, l in zip(pts, labels))
        out.append((f"{names}", pts + negatives, list(labels) + [0] * len(negatives), None))
    if not out:
        raise ValueError("nothing to segment: pass points, boxes, or both")
    return out


# --------------------------------------------------------------------------- main entry
def sam_mask(source: str | Path | Image.Image,
             points=(),
             boxes=(),
             labels: list[int] | None = None,
             negatives=(),
             device: str = "cuda",
             scales: tuple[int, ...] = DEFAULT_SCALES,
             combine: str = "union",
             grow: int = 0,
             min_component: int = 0,
             max_fraction: float = MAX_FRACTION,
             min_agreement: float = MIN_AGREEMENT,
             model_dir: Path = SAM_MODEL,
             sam: Sam2 | None = None) -> SamMasks:
    """Segment every prompted object with SAM 2.1 and union the results into one mask.

    source      photo path, or an already-open RGB image.
    points      positive click points in photo pixels. Each point is its OWN prompted object.
    boxes       one prompt per box, (x0, y0, x1, y1) inclusive, in photo pixels.
    labels      per-point labels for `points` (1 include, 0 exclude), or None to make each point
                its own object. With labels, all the points form ONE object.
    negatives   points that are "not this" for every object.
    scales      crop side lengths in photo pixels to sweep (see DEFAULT_SCALES).
    combine     "union" the per-crop masks (default) or "largest" - keep only the single biggest
                one, which is stricter and drops anything only the tight crop found.
    grow        dilate the union by this many px. A few-pixel-wide strap gives the inpainter
                almost nothing to work from; 0 keeps SAM's own boundary.
    min_component  drop pieces smaller than this many px. 0 (default) keeps everything, because a
                 strap cut into four pieces by her hair is four legitimate pieces.
    max_fraction  reject any single-crop candidate covering more than this share of the frame.
    min_agreement  reject a wider crop unless one of its candidates has at least this IoU against
                 the mask the tighter crops agreed on. Without it a wide crop around a strap
                 point returns the whole person and the union silently swallows her.

    Returns a SamMasks. `.mask` is uint8 0/255 at the photo's own resolution, which is exactly
    what `remove_object.py --mask <file>` reads (white = repaint, thresholded at 127).
    """
    t0 = time.time()
    photo = source if isinstance(source, Image.Image) else Image.open(source)
    if photo.mode != "RGB":
        photo = photo.convert("RGB")
    W, H = photo.size
    runner = sam if sam is not None else Sam2(device, model_dir)

    groups = _groups(points, boxes, labels, negatives)
    for _, gpts, _, gbox in groups:
        for x, y in (gpts if gbox is None else []):
            if not (0 <= x < W and 0 <= y < H):
                raise ValueError(f"point ({x}, {y}) is outside the {W}x{H} photo")
        if gbox is not None:
            x0, y0, x1, y1 = gbox
            if not (0 <= x0 < x1 < W and 0 <= y0 < y1 < H):
                raise ValueError(f"box {gbox} is not inside the {W}x{H} photo")
        if not gpts and gbox is None:
            raise ValueError("a prompt with no points and no box")
        if not any(gpts) and gbox is None:
            raise ValueError(f"{gpts} are all negative - there is nothing to segment")

    objects: list[ObjectMask] = []
    for gname, gpts, glabels, gbox in groups:
        ref = gbox if gbox is not None else (gpts[0][0], gpts[0][1], gpts[0][0], gpts[0][1])
        if gbox is not None:
            # A box knows its own size, so the sweep is scaled up to fit it: a 900-px box in a
            # 384-px crop is guaranteed to be cut in half, which manufactures a bad mask.
            longest = max(gbox[2] - gbox[0], gbox[3] - gbox[1])
            sides = sorted({max(int(s), int(longest * 1.7)) for s in scales})
        else:
            sides = sorted({int(s) for s in scales})

        # SAM's three candidates are meant to be subpart / part / whole, and which one is "best"
        # depends on how much of the frame it can see. Measured here: prompted on the strap, a
        # 384 px crop returns the strap alone (4,927 px) while a 1024 px crop returns the strap
        # AND the bag body AND a slab of her white shirt (22,658 px) - and SAM's own IoU score
        # prefers the wide one (0.688 vs 0.800 is close enough that argmax picks the wrong thing
        # once the negatives are in). So the tightest crop decides and every wider crop has to
        # agree with it: the candidate chosen is the one with the best IoU against the mask so
        # far, exactly the tie-break refine_masks.py uses with its coarse region as `ref`. The
        # tight crop itself has no reference yet, so it takes SAM's own argmax.
        acc = np.zeros((H, W), bool)
        runs: list[ScaleRun] = []
        per_side: dict[int, np.ndarray] = {}
        for side in sides:
            cb = crop_for(ref, side, W, H)
            logits, ious = runner.segment(photo, cb, gpts, glabels, gbox)
            agree = None
            if acc.any():
                agree = [_mask_iou(logits[i] > 0, acc[cb[1]:cb[3], cb[0]:cb[2]]) for i in range(3)]
                best = int(np.argmax(agree))
            else:
                best = int(np.argmax(ious))
            full = np.zeros((H, W), bool)
            full[cb[1]:cb[3], cb[0]:cb[2]] = logits[best] > 0
            run = ScaleRun(side, best, float(ious[best]), int(full.sum()), components(full),
                           mask_box(full), agreement=None if agree is None else float(agree[best]))
            if full.mean() > max_fraction:
                run.rejected = (f"covers {full.mean():.1%} of the frame, over the "
                                f"{max_fraction:.0%} limit - that is not this object")
            elif agree is not None and max(agree) < min_agreement:
                # No candidate resembles what the tighter crops found, so this crop is looking at
                # a different object entirely - a wide crop around a strap point happily returns
                # the whole person, and unioning that in would repaint her.
                run.rejected = (f"no candidate agrees with the tighter crops (best IoU "
                                f"{max(agree):.2f} < {min_agreement:.2f})")
            else:
                run.new_pixels = int((full & ~acc).sum())
                acc |= full
                per_side[side] = full
            runs.append(run)

        good = [r for r in runs if not r.rejected]
        if not good:
            raise ValueError(f"every crop size was rejected for {gname!r}: "
                             f"{[r.rejected for r in runs]}. Try a --box, or a --neg point on "
                             f"whatever it grabbed.")
        if combine == "largest":
            acc = per_side[max(good, key=lambda r: r.pixels).side]
        elif combine != "union":
            raise ValueError(f"combine must be 'union' or 'largest', not {combine!r}")
        objects.append(ObjectMask(gname, gpts, glabels, gbox, acc, runs))

    union = np.zeros((H, W), bool)
    for o in objects:
        union |= dilate(o.mask, grow)

    # Speck removal happens on the union, never per object. Removing pieces from one object's own
    # mask lets the SAME pixels survive via a neighbouring object whose mask still has them, which
    # is how this briefly produced a 99.999%-of-frame union from --min-component 400.
    union, dropped, dropped_px = drop_small(union, min_component)
    return SamMasks((union * 255).astype(np.uint8), objects, (W, H), time.time() - t0,
                    dropped=dropped, dropped_px=dropped_px)


# --------------------------------------------------------------------------- output files
def preview(photo: Image.Image, mask: np.ndarray, objects: list[ObjectMask] | None = None,
            alpha: float = 0.45) -> Image.Image:
    """The photo with the mask tinted red, its boundary stroked white, and the prompts marked.

    This is the artefact that makes the mask checkable. A flat tint is hard to read against a
    photo, so the boundary is stroked and every prompt is drawn where it was clicked - green for
    positive, blue for negative - which is how you spot a mask sitting on the arm instead of the
    bag. The prompt markers matter because a mask that has drifted off its own click is the
    failure mode that still looks plausible.
    """
    b = as_binary(mask)
    tint = Image.new("RGB", photo.size, (255, 0, 0))
    out = Image.composite(Image.blend(photo, tint, alpha), photo, Image.fromarray(b * 255))
    edge = np.zeros_like(b)
    edge[1:, :] |= b[1:, :] != b[:-1, :]
    edge[:, 1:] |= b[:, 1:] != b[:, :-1]
    out.paste(Image.new("RGB", photo.size, (255, 255, 255)), (0, 0),
              Image.fromarray((edge > 0).astype(np.uint8) * 255))
    d = ImageDraw.Draw(out)
    for o in objects or []:
        for (x, y), lab in zip(o.points, o.labels):
            c = (0, 255, 0) if lab else (0, 140, 255)
            d.ellipse([x - 8, y - 8, x + 8, y + 8], outline=c, width=3)
            d.line([(x - 17, y), (x + 17, y)], fill=c, width=2)
            d.line([(x, y - 17), (x, y + 17)], fill=c, width=2)
        if o.box:
            d.rectangle(list(o.box), outline=(0, 255, 255), width=3)
    return out


def output_paths(out: Path) -> tuple[Path, Path]:
    """`<out>_mask.png` and `<out>_mask_preview.png`, without doubling `_mask`.

    `--out outputs/masks/photo_mask.png` has to produce exactly that file, and `--out
    outputs/masks/photo.png` has to produce the same pair under remove_object.py's own naming
    (`<stem>_mask.png`, see its `brush_session`). Both spellings are in use, so a trailing `_mask`
    is treated as already being the mask.
    """
    stem = out.name
    for suffix in (".png", ".jpg", ".jpeg", ".webp", ".bmp"):
        if stem.lower().endswith(suffix):
            stem = stem[: -len(suffix)]
            break
    if stem.lower().endswith("_mask"):
        stem = stem[: -len("_mask")]
    p = out.with_name(stem + "_mask.png")
    return p, p.with_name(stem + "_mask_preview.png")


def write_outputs(result: SamMasks, photo: Image.Image, out: Path, image_name: str = "",
                  log=print) -> tuple[Path, Path]:
    """Write the mask and its preview at the photo's own resolution, and say where they went."""
    mp, pp = output_paths(out)
    mp.parent.mkdir(parents=True, exist_ok=True)
    result.as_image().save(mp)
    preview(photo, result.mask, result.objects).save(pp)
    log(f"wrote {mp}  ({mp.stat().st_size / 1024:.0f} KB, white = repaint)")
    log(f"wrote {pp}  ({pp.stat().st_size / 1024:.0f} KB) - LOOK AT THIS before spending a "
        f"diffusion run")
    log(f"next:  venv/Scripts/python.exe scripts/remove_object.py {image_name or 'photo.jpg'} bag "
        f"--mask {mp}")
    return mp, pp


# --------------------------------------------------------------------------- CLI
def _pair(text: str) -> tuple[int, int]:
    parts = text.replace(" ", "").split(",")
    if len(parts) != 2 or not all(p.lstrip("-").isdigit() for p in parts):
        raise argparse.ArgumentTypeError(f"expected x,y - got {text!r}")
    return int(parts[0]), int(parts[1])


def _quad(text: str) -> tuple[int, int, int, int]:
    parts = text.replace(" ", "").split(",")
    if len(parts) != 4 or not all(p.lstrip("-").isdigit() for p in parts):
        raise argparse.ArgumentTypeError(f"expected x0,y0,x1,y1 - got {text!r}")
    return tuple(int(p) for p in parts)  # type: ignore[return-value]


def _scales(text: str) -> tuple[int, ...]:
    parts = [p for p in text.replace(" ", "").split(",") if p]
    if not parts or not all(p.isdigit() for p in parts):
        raise argparse.ArgumentTypeError(
            f"expected a comma-separated list of integers - got {text!r}")
    v = tuple(sorted({int(p) for p in parts}))
    if min(v) < 64:
        raise argparse.ArgumentTypeError("crop sizes must be at least 64 px")
    return v


def interactive(photo: Image.Image, sam: Sam2, scales: tuple[int, ...], out: Path,
                device: str, combine: str, grow: int, max_fraction: float,
                min_component: int = 0) -> int:
    """Keep taking points from stdin until the preview looks right.

    A console cannot show a clickable canvas without a server and a websocket, and `mask_brush.py`
    already settled on files-as-the-interface for the same reason. So this is that idea in a loop:
    type a coordinate, the mask and preview are rewritten, look at the preview, type again. Each
    positive point starts a NEW prompted object, because the strap and the bag body are two
    objects and one prompt merges them into a lump.
    """
    W, H = photo.size
    mp, pp = output_paths(out)
    mp.parent.mkdir(parents=True, exist_ok=True)
    ref = pp.with_name(pp.stem + "_photo.jpg")
    photo.save(ref, quality=92)
    print(f"""
  photo {W}x{H}. A copy to read coordinates off (any image viewer with a pixel grid) is at
    {ref}

  Each line is one of
    963,1080                    positive point - starts a NEW object, drawn green
    -1080,1450                  negative point - "not this", for every object, drawn blue
    box 930,995,1020,1250       replace everything with one box prompt, drawn cyan
    drop                        remove the last object
    undo                        remove the last prompt from the current object
    scales 384,640              change the crop sizes being swept
    grow 8                      change the dilation applied to the union
    min-component 200           drop pieces smaller than this many px
    go                          write the mask and finish
    q                           quit without writing
""")
    objects: list[dict] = []      # {"points": [...], "labels": [...], "box": None | quad}
    result: SamMasks | None = None

    def recompute() -> SamMasks:
        return run_groups(photo, sam, objects, scales, combine, grow, max_fraction, device,
                          min_component)

    def emit(r: SamMasks) -> SamMasks:
        """Write the mask and preview after every change, so the next click is made against the
        result of the last one. A console cannot show the mask any other way."""
        r.as_image().save(mp)
        preview(photo, r.mask, r.objects).save(pp)
        per = ", ".join(f"{o.name}: {o.pixels:,}px/{o.n_components()} piece(s)" for o in r.objects)
        print(f"  -> {per}")
        print(f"  union {int((r.mask > 127).sum()):,} px; wrote {mp.name} and {pp.name}")
        print("  look at the preview, then type the next point, or 'go'")
        return r

    def try_emit() -> SamMasks | None:
        """Recompute and show it, or explain why it could not be done and keep the old one."""
        nonlocal result
        try:
            result = emit(recompute())
        except ValueError as e:
            print(f"  {e}")
        return result

    while True:
        try:
            line = input("  > ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\n  (no more input - writing what is here)")
            break
        if not line:
            continue
        low = line.lower()
        if low in ("q", "quit", "exit"):
            print("  quit without writing")
            return 1
        if low == "go":
            # Recomputed, not just written: the last `scales`/`grow`/`min-component` may have landed
            # after the last point, and writing the stale result would silently ignore it.
            if objects:
                try_emit()
            break
        if low == "drop":
            print(f"  dropped {objects.pop()['points']}" if objects else "  nothing to drop")
            if objects:
                emit(recompute())
            continue
        if low.startswith(("scales", "grow", "min-component")):
            key, _, arg = line.partition(" ")
            try:
                if key.lower() == "scales":
                    scales = _scales(arg)
                elif key.lower() == "grow":
                    grow = int(arg)
                else:
                    min_component = int(arg)
            except (ValueError, argparse.ArgumentTypeError) as e:
                print(f"  {e}")
                continue
            print(f"  scales {list(scales)}, grow {grow}, min-component {min_component}")
            if objects:
                result = try_emit()
            continue
        if low == "undo" and objects and objects[-1]["points"]:
            objects[-1]["points"].pop()
            objects[-1]["labels"].pop()
            print(f"  last prompt now {objects[-1]['points']}")
            if objects[-1]["points"]:
                emit(recompute())
            continue
        try:
            if low.startswith("box"):
                objects = [{"points": [], "labels": [], "box": _quad(line.split(None, 1)[1])}]
                print(f"  box {objects[0]['box']}")
            elif line.startswith("-"):
                if not objects:
                    print("  no object yet - a negative point has nothing to exclude from")
                    continue
                p = _pair(line[1:])
                for o in objects:
                    o["points"].append(p)
                    o["labels"].append(0)
                print(f"  negative {p}")
            else:
                p = _pair(line)
                objects.append({"points": [p], "labels": [1], "box": None})
                print(f"  positive {p} (object {len(objects)})")
        except (ValueError, IndexError, argparse.ArgumentTypeError) as e:
            print(f"  {e}")
            continue
        if not objects:
            continue
        try_emit()

    if not objects or result is None:
        print("  nothing was prompted, so nothing was written")
        return 1
    result.report(log=lambda s: print(f"  {s}"))
    write_outputs(result, photo, out, log=print)
    return 0


def run_groups(photo: Image.Image, sam: Sam2, objects: list[dict], scales, combine, grow,
               max_fraction, device, min_component=0) -> SamMasks:
    """One sam_mask() pass per interactive object, then union - a box object and a point object
    cannot share a call, because boxes cannot be padded across objects (see the docstring)."""
    t0 = time.time()
    masks: list[ObjectMask] = []
    for o in objects:
        if o["box"] is not None:
            r = sam_mask(photo, boxes=[o["box"]], scales=scales, combine=combine,
                         max_fraction=max_fraction, device=device, sam=sam)
        else:
            r = sam_mask(photo, points=o["points"], labels=o["labels"], scales=scales,
                         combine=combine, max_fraction=max_fraction, device=device, sam=sam)
        masks += r.objects
    union = np.zeros((photo.size[1], photo.size[0]), bool)
    for o in masks:
        union |= dilate(o.mask, grow)
    union, dropped, dropped_px = drop_small(union, min_component)
    return SamMasks((union * 255).astype(np.uint8), masks, photo.size, time.time() - t0,
                    dropped=dropped, dropped_px=dropped_px)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("image", type=Path)
    ap.add_argument("--point", type=_pair, action="append", default=[], metavar="x,y",
                    help="positive click in photo pixels; repeatable, and each one is a SEPARATE "
                         "object - that is how the strap and the bag body are asked for")
    ap.add_argument("--neg", type=_pair, action="append", default=[], metavar="x,y",
                    help="negative click - 'not this' - applies to every object; repeatable")
    ap.add_argument("--box", type=_quad, action="append", default=[], metavar="x0,y0,x1,y1",
                    help="box prompt, inclusive; repeatable. Replaces --point/--neg")
    ap.add_argument("--labels", type=int, nargs="+", default=None, metavar="L",
                    help="one label per --point (1 include, 0 exclude) to make them ONE object "
                         "instead of one object each. Cannot be combined with --neg or --box")
    ap.add_argument("--scales", type=_scales, default=DEFAULT_SCALES, metavar="384,640,1024",
                    help="crop side lengths in px to sweep. Each is squashed to SAM's fixed "
                         f"1024x1024 input, so these are the magnifications. Default "
                         f"{list(DEFAULT_SCALES)}")
    ap.add_argument("--combine", choices=["union", "largest"], default="union",
                    help="union the per-crop masks (default), or keep only the biggest one")
    ap.add_argument("--grow", type=int, default=0, metavar="N",
                    help="dilate the union by N px. A few-pixel-wide strap gives the inpainter "
                         "almost nothing to work from; remove_object.py widens its own strap mask "
                         "by 3x for the same reason. 0 keeps SAM's boundary")
    ap.add_argument("--min-component", type=int, default=0, metavar="N",
                    help="drop mask pieces smaller than N px. 0 (default) keeps everything: a "
                         "strap cut into four pieces by her hair is four legitimate pieces, and "
                         "the smallest can be ~100 px")
    # argparse runs every help string through `%`-formatting, so a literal % here has to be
    # doubled or --help dies with "ValueError: incomplete format" and the whole script looks
    # broken to anything that discovers it by asking what it can do (the Studio does).
    ap.add_argument("--max-fraction", type=float, default=MAX_FRACTION, metavar="F",
                    help="reject a single-crop candidate covering more than this share of the "
                         f"frame. Default {MAX_FRACTION * 100:.0f} percent")
    ap.add_argument("--out", type=Path, default=None,
                    help="mask path. Writes <stem>_mask.png and <stem>_mask_preview.png beside it, "
                         "dropping a redundant trailing '_mask'")
    ap.add_argument("--interactive", action="store_true",
                    help="read further points from stdin until the preview looks right")
    ap.add_argument("--device", choices=["auto", "cuda", "cpu"], default="auto")
    ap.add_argument("--gpu-max-used", type=float, default=0.8)
    args = ap.parse_args(argv)

    from devices import pick_device, quiet

    quiet()
    if not args.image.exists():
        raise SystemExit(f"no photo at {args.image}")
    photo = Image.open(args.image).convert("RGB")
    device = pick_device(args.device, args.gpu_max_used, "SAM 2.1 masks")
    t0 = time.time()
    sam = Sam2(device)
    print(f"SAM 2.1 loaded ({time.time() - t0:.1f}s) on {device}")

    out = args.out or (ROOT / "outputs" / "masks" / f"{args.image.stem}_mask.png")
    if args.interactive:
        return interactive(photo, sam, args.scales, out, device, args.combine, args.grow,
                           args.max_fraction, args.min_component)
    if not args.point and not args.box:
        ap.error("nothing to segment: give --point, --box, or --interactive")
    if args.labels is not None and (args.neg or args.box):
        ap.error("--labels cannot be combined with --neg or --box: one object per box, and "
                 "--neg already attaches to every object")

    r = sam_mask(photo, points=args.point, boxes=args.box, labels=args.labels,
                 negatives=args.neg, scales=args.scales, combine=args.combine, grow=args.grow,
                 min_component=args.min_component, max_fraction=args.max_fraction,
                 device=device, sam=sam)
    r.report()
    write_outputs(r, photo, out, args.image.name)
    return 0


if __name__ == "__main__":
    sys.exit(main())
