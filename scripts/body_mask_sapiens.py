"""A mask of the PERSON, not of the outfit - from Sapiens' 28 body parts.

Why this file exists
--------------------
`body_metrics.measure(..., target="body")` asks `plausibility()` to hold the numbers to
`ANATOMY`, and on the 12 photos in `outputs/train_analysis` that gate fired on all 12. The
reason is not that the geometry is wrong - `body_metrics` measures breadths across the
body's own axis - it is that the only mask available was `silhouette_mask()`, and that mask
is built out of a *clothes* parser's labels. Four of the twelve fail, all the same way - the
shoulder line finds the garment or the hair instead of the shoulders:

    photo   what `silhouette_mask()` measures            hip/shoulder   with this mask
    0008    hair drapes over her shoulders and is         2.12           0.90
            deleted, so the shoulder line finds
            only her tube top's 274 px
    0009    same, on a different outfit: the shoulder      2.08           0.94
            line is left at 310 px
    0010    ...                                            1.48           1.09
    0037    ...                                            1.41           0.94

`hair:145 Lower_Clothing:137 Left_Upper_Arm:76 Upper_Clothing:67 Torso:41` is what the
shoulder line of photo_0008 actually crosses in Sapiens' own labels: 145 px of HAIR and only
41 px of TORSO. Delete the hair and the shoulder line is left with a swimsuit strap.

What Sapiens gives that a clothes parser cannot
-----------------------------------------------
`refine_masks.sapiens_probs()` already runs Meta Sapiens-1B and maps its 28 classes onto this
project's labels. That mapped array is lossy for this job - upper and lower arm collapse into
one 'arm' id - so this module keeps the **raw 28** and names the parts itself, reading the
class names from `refine_masks.SAPIENS_CLASSES` so there is still one list to maintain.

Four rules, each with the measurement that decided it. All four are about the difference
between *the person* and *the thing they are wearing or carrying*.

**1. The head, the hair and the mouth are out.** They sit above the trunk, and Sapiens puts
hair on the shoulder line on **10 of the 12 photos** (149 px of it on photo_0008, 287 px on
photo_0015, 284 px on photo_0077; none on photo_0026 or photo_0099). A shoulder under hair is
not narrower, it is *hidden* - and the only way to un-hide it is to measure the trunk, which is
what the remaining classes are for.

**2. Hands and FOREARMS are out; upper arms stay in.** This is the rule that moves the most,
and it is the one that needs the most explaining, because it is the opposite of rule 1 at the
shoulder line.

  * A forearm is an appendage hanging *in front of* the trunk. Counting it is counting the
    arm twice. Measured on photo_0008 with everything else identical: the waist line reads
    **1811 px with the forearms and hands in and 542 px with them out**, against a shoulder of
    717 px - a waist three times the width of the shoulders, which `ANATOMY` rejects as
    impossible and rightly so.
  * An upper arm is not. At the shoulder line the deltoid *is* the shoulder: acromion to
    acromion is measured across the top of the arm. Drop the upper arms as well and photo_0008
    loses 717 px -> 274 px of shoulder (all that is left is her tube top) and
    `hip_over_shoulder` goes back to 2.36. Unclosed, over the 12 photos: 4/12 usable with the
    upper arms in, 1/12 with them out.
  * The cut is at the elbow because that is the one joint Sapiens labels. SegFormer's single
    'arm' id cannot make the cut at all, which is a large part of why its mask cannot serve
    this target.

**3. Footwear and `Apparel` are out.** Shoes, socks and bags are objects. Dropping the footwear
is a genuine no-op here - `shoulder/waist/hip` came out identical on all 12 photos, because
none of the three sampling lines reaches the floor - but a bag is not, and `Apparel` changed
`photo_0033`'s hip from 321 to 374 and `photo_0077`'s waist and hip from 421/597 to 553/665.
Neither changed a verdict, and both changed a number.

**4. The mask is closed with a radius of 0.10 of the torso span.** A person's outline has no
notch in it; a mask of one does, and `_at(pick="min")` reads the notch as the waist. Two kinds
appear at the waist line on this set, and both are visible in `photo_0033` with `close_frac=0`:

    frac   raw span/ink/runs        closed span/ink/runs
    0.657  248 / 147 / 2            252 / 254 / 1
    0.668  131 / 133 / 1            252 / 254 / 1

One sample line apart - about five pixels - the mask goes from 248 px wide to 131 px wide. The
248 px is the crop top and a forearm lying across it (the gap of 101 px between the two runs is
the arm); the 131 px is the bare midriff below the hem. No waist narrows by half in five
pixels. The closing removes the notch, both rows read ~252 px, and the waist stops being the
notch. `photo_0041` is the same thing with no forearm involved - her arm crosses the waist at
f=0.657, the line splits into two runs 7 px apart, and the band minimum goes 240 -> 311.

The radius is measured, not chosen: at 0.05 it bridges nothing on this set (`photo_0033` still
131 px, `photo_0041` still 240 px) and the count stays at 4/12; at 0.10 it is 6/12; at 0.20 no
further photo becomes usable and `photo_0009`'s waist jumps 404 -> 619 px for nothing. Pass
`close_frac=0` to see the unclosed mask, or any other value, and check it yourself.

The closing has one side effect worth naming: it also fills the notch a *removed* hanging
forearm leaves, so where a forearm is thicker than 0.10 of the torso span it grows back a
little. Measured on the 12 photos the waist moves by 0 to 142 px - 0 on photo_0008 and
photo_0099, +72 on photo_0041, and the worst, +142 on photo_0021, whose arm crosses her waist
anyway. It is a real effect, not a free lunch.

What this still cannot do, stated plainly
------------------------------------------
A single photograph cannot see a body under a dress. Sapiens' `Torso` class is 1.9-2.7% of the
image on these photos because it only covers *bare* trunk; everything else is
`Upper_Clothing`/`Lower_Clothing`, which sit over the hip and the waist. So where the hip is
under a skirt the returned hip is the skirt, an upper bound rather than the person. Six of the
twelve refuse, and each for a reason that is in the photo rather than in the code:

    photo   refuses because                                      violation
    0015    the skirt widens all the way down the hip band       hip_over_shoulder=1.42 (max 1.35)
    0021    her arm crosses the waist, and the closing welds     waist_over_hip=1.24 (max 1.10)
            it into the trunk, so the waist reads as the widest
            thing on her body frame
    0026    both arms are up behind her head, so the shoulder    waist_over_hip=0.53 (min 0.60)
            line measures her arm span, not her shoulders
    0077    seated in profile, knees up - there is no standing   hip_over_shoulder=2.55
            hip to read
    0099    a swimsuit; the narrowest row of the waist band is  hip_over_shoulder=1.39
            the suit's own shoulder line, not a waist
    0104    a cut-out dress; the hip band lands on the gap        waist_over_shoulder=0.52 (min 0.55)
            between two pieces

That is the method's ceiling, not a bug to tune away. `photo_0099` misses its bound by 2.7% and
`photo_0104` and `photo_0015` by 4.9% and 5.2% - three refusals that a slightly wider `ANATOMY`
or a slightly different `HALF_BAND` would wave through. Nudging either to catch them would be
fitting the gate to twelve photographs, so they stay refused.

LICENCE
-------
Meta Sapiens is **CC-BY-NC-4.0 - non-commercial use only**, and the checkpoint here is
`sapiens_1b_goliath_best_goliath_mIoU_7994_epoch_151_torchscript.pt2` (4.5 GB). It is fine for
this project's research use and it is **not** fine for anything a customer pays for. Three
things make that visible rather than buried in a docstring:

  * `LICENCE` and `NON_COMMERCIAL` are module-level, so a caller can branch on it.
  * `measure_body()` copies both into every result dict, next to `mask_source`, so a number
    that came from Sapiens carries its licence wherever it is written.
  * `licence_notice()` returns the one line to put in a report or a UI.

The model is loaded **lazily**, on the first call that needs it, and cached per device: the
`torch.jit.load` of that 4.5 GB checkpoint measured 3.0 s and a 1920x1440 pass 2.9 s on this
machine, so running Sapiens over the 12 training photos is ~80 s rather than ~5 minutes.
`import body_mask_sapiens` itself costs 0.09 s and pulls in no torch and no cv2, because
`test_body_metrics.py` imports `body_metrics` on every run and has to stay fast. `release()`
drops the model again.
"""

from __future__ import annotations

import warnings
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
SAPIENS_MODEL = (ROOT / "checkpoints" / "sapiens-seg-1b" /
                 "sapiens_1b_goliath_best_goliath_mIoU_7994_epoch_151_torchscript.pt2")

LICENCE = "Sapiens (Meta) is CC-BY-NC-4.0: NON-COMMERCIAL use only"
NON_COMMERCIAL = True
# The short form `measure_body()` writes into every result, so it matches the wording
# `analyze_person.py` already puts in report.json's "parser" field.
LICENCE_MARKER = "CC-BY-NC-4.0, non-commercial"

# The radius of the closing that removes the discontinuities, as a fraction of the torso span.
# See rule 4 in the module docstring for the measurement that picks it.
CLOSE_FRAC = 0.10

_INPUT = (768, 1024)                                     # Sapiens' own letterbox target
_IMAGENET_MEAN = (123.675, 116.28, 103.53)
_IMAGENET_STD = (58.395, 57.12, 57.375)

# The cached torchscript module, per device. None until something asks for a photo.
_MODEL: dict[str, object] = {}
_MODEL_WARNED: set[str] = set()
_PART_IDS: dict[str, int] | None = None


# ----------------------------------------------------------------------------- the classes
def part_ids() -> dict[str, int]:
    """Sapiens' 28 class names -> ids, read from `refine_masks` so there is one list.

    Imported lazily: `refine_masks` pulls in torch and cv2 at module level, and this module
    is imported by tests that must stay fast.
    """
    global _PART_IDS
    if _PART_IDS is None:
        import refine_masks  # noqa: PLC0415

        _PART_IDS = {name: i for i, name in enumerate(refine_masks.SAPIENS_CLASSES)}
    return _PART_IDS


def _keep_ids() -> tuple[int, ...]:
    """The Sapiens classes the body mask keeps, as ids.

    Everything not listed is removed, so the mask is defined by what it *is* rather than by a
    growing exclusion list that would have to be revisited for every new Sapiens class.

    `Upper_Clothing` and `Lower_Clothing` stay IN, and this is the least obvious call in the
    file. A garment is not the body, but a garment *on the trunk* is the best available
    estimate of it - a dress's waist is the body's waist, and its shoulder is the body's
    shoulder. `Torso` alone covers only bare skin, 1.9-2.7% of these photos, which leaves
    `measure()` sampling lines that cross nothing. What stays out is everything worn or
    carried somewhere else: `Apparel` is Sapiens' catch-all for accessories, and a bag strap
    across the hip is not a hip. The consequence of keeping the clothing is stated in the
    module docstring: where the hip is under a flared skirt, the hip that comes back is the
    skirt, an upper bound rather than the person, and `plausibility()` is what catches it.
    """
    ids = part_ids()
    keep = ["Torso",
            "Upper_Clothing", "Lower_Clothing",       # the garment ON the trunk - see above
            "Left_Upper_Arm", "Right_Upper_Arm",       # the shoulder IS the deltoid (rule 2)
            "Left_Upper_Leg", "Right_Upper_Leg",
            "Left_Lower_Leg", "Right_Lower_Leg",
            "Left_Foot", "Right_Foot"]
    return tuple(ids[n] for n in keep)


def licence_notice() -> str:
    """The one line a caller must pass on: model, licence, and what that forbids."""
    return (f"body mask from Meta Sapiens-1B ({SAPIENS_MODEL.name}); {LICENCE}. "
            "Do not use this path in a commercial product.")


# ----------------------------------------------------------------------------- the model
def release(device: str | None = None) -> None:
    """Drop the cached Sapiens module and the GPU memory it holds.

    Worth calling before anything else needs the card - the 1B model is 4.5 GB and
    `refine_masks.refine()` deliberately frees the GPU before SAM 2.1 loads.
    """
    devices = [device] if device else list(_MODEL)
    for dev in devices:
        _MODEL.pop(dev, None)
    try:
        import torch  # noqa: PLC0415

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:
        pass


def _load(device: str):
    import torch  # noqa: PLC0415

    if device not in _MODEL:
        if device not in _MODEL_WARNED:
            _MODEL_WARNED.add(device)
            warnings.warn(licence_notice(), RuntimeWarning, stacklevel=3)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", FutureWarning)   # torch.jit.load deprecation notice
            _MODEL[device] = torch.jit.load(str(SAPIENS_MODEL), map_location=device).eval()
    return _MODEL[device]


def sapiens_probs(img: "PIL.Image.Image", device: str | None = None) -> np.ndarray:
    """Raw Sapiens-1B body-part probabilities, (28, H, W) float16, at the photo's own size.

    Same letterbox, normalisation and upsampling as `refine_masks.sapiens_probs()` - checked,
    the two agree to the last bit on photo_0037 (max abs difference 0.0 over the 28 x 1920 x
    1440 float16 array). The difference is that this returns the **28 classes unmapped**,
    because the body mask needs to tell an upper arm from a forearm and left from right, which
    the project's own label map has already thrown away.

    The model is loaded on the first call and cached; `release()` frees it.
    LICENSE: Sapiens is CC-BY-NC-4.0 - non-commercial use only.
    """
    import torch  # noqa: PLC0415
    from PIL import Image  # noqa: PLC0415

    if not SAPIENS_MODEL.exists():
        raise FileNotFoundError(
            f"{SAPIENS_MODEL} is missing - run scripts/download_image_models.py --sapiens")
    if device is None:
        from devices import pick_device  # noqa: PLC0415

        device = pick_device(stage="sapiens body mask")

    w, h = img.size
    scale = min(_INPUT[0] / w, _INPUT[1] / h)
    nw, nh = round(w * scale), round(h * scale)
    ox, oy = (_INPUT[0] - nw) // 2, (_INPUT[1] - nh) // 2
    canvas = Image.new("RGB", _INPUT)
    canvas.paste(img.resize((nw, nh), Image.BICUBIC), (ox, oy))

    x = torch.from_numpy(np.array(canvas)).permute(2, 0, 1).float()
    mean = torch.tensor(_IMAGENET_MEAN)[:, None, None]
    std = torch.tensor(_IMAGENET_STD)[:, None, None]
    x = ((x - mean) / std)[None].to(device)

    model = _load(device)
    with torch.no_grad():
        logits = model(x).float()                              # (1, 28, H/2, W/2)
    # upsample inside the letterbox, crop the padding off, then take it to the photo's size
    logits = torch.nn.functional.interpolate(logits, size=_INPUT[::-1], mode="bilinear",
                                             align_corners=False)[..., oy:oy + nh, ox:ox + nw]
    p28 = torch.nn.functional.interpolate(logits, size=(h, w), mode="bilinear",
                                          align_corners=False).softmax(1)[0].cpu()
    return p28.numpy().astype(np.float16)


# ----------------------------------------------------------------------------- the mask
def part_map(source: "PIL.Image.Image | str | Path | np.ndarray",
             device: str | None = None) -> np.ndarray:
    """Sapiens' 28-class argmax, (H, W) uint8, at the photo's own resolution.

    Accepts whatever a caller is likely to already have, so a caller that ran Sapiens for
    another reason does not pay for it twice:

      * a PIL image or a path          -> `sapiens_probs()` runs (needs the checkpoint)
      * a (28, H, W) probability array -> used as it is
      * a (H, W) integer array         -> taken as the class map already
    """
    from pathlib import Path as _Path  # noqa: PLC0415

    from PIL import Image  # noqa: PLC0415

    if isinstance(source, (str, _Path)):
        source = Image.open(source).convert("RGB")
    if isinstance(source, Image.Image):
        source = sapiens_probs(source, device)
    elif hasattr(source, "convert"):                 # some other image type: go via PIL
        source = sapiens_probs(Image.fromarray(np.asarray(source)), device)
    arr = np.asarray(source)
    if arr.ndim == 3:
        if arr.shape[0] != len(part_ids()):
            raise ValueError(
                f"expected Sapiens' {len(part_ids())} body-part classes, got an array with "
                f"{arr.shape[0]} channels - `refine_masks.sapiens_probs()` returns the project's "
                "own 20 labels, which have already merged the upper and lower arm and cannot "
                "serve this mask; run `body_mask_sapiens.sapiens_probs()` instead")
        # Background has to be able to win, or every pixel with a non-zero tail becomes body.
        return arr.argmax(0).astype(np.uint8)
    if arr.ndim != 2:
        raise ValueError(f"cannot read a Sapiens source of shape {arr.shape}")
    if arr.dtype.kind == "f" and not np.all(np.equal(np.rint(arr), arr)):
        raise ValueError("a 2-D float array is not a class map - pass the (28, H, W) "
                         "probabilities instead of their argmax")
    return arr.astype(np.uint8)


def close_trunk(mask: np.ndarray, span: float | None, close_frac: float = CLOSE_FRAC) -> np.ndarray:
    """Close the mask's notches, with a radius set by the torso span.

    A person's outline has none. See rule 4 in the module docstring - this is what stops
    `photo_0033`'s waist line reading the 131-px midriff notch between a 248-px crop top and a
    skirt, and what welds `photo_0041`'s waist line back into one run where her arm crosses it.

    `span` is `body_metrics.axis_frame(pose)["span"]`, in pixels. Pass None, or
    `close_frac=0`, to get the unclosed mask - which is 4/12 usable instead of 6/12.
    """
    if not span or close_frac <= 0:
        return mask
    import cv2  # noqa: PLC0415

    r = max(3, int(round(close_frac * float(span))))
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1,) * 2)
    return cv2.morphologyEx(mask.astype(np.uint8), cv2.MORPH_CLOSE, k).astype(bool)


def body_mask(source: "PIL.Image.Image | str | Path | np.ndarray", pose: dict | None = None,
              close_frac: float = CLOSE_FRAC, device: str | None = None) -> np.ndarray:
    """A mask of the person - trunk and limbs, no head, no hair, no hands, no forearms.

    `source` is whatever `part_map()` takes; `pose` is only used for its torso span, which
    sets the closing radius, so the result is at the resolution the measurement will read it
    at. The returned mask is what `body_metrics.measure(..., target="body")` wants.

    It is emphatically NOT a fit form. Clothing on the trunk is kept - a garment hanging off
    the body is still where the body is, and nothing else in the frame is - which is why a
    flared lower garment still reads as the hip. See the module docstring: six of the twelve
    measured photos refuse, and refusing is the correct answer for them.
    """
    span = None
    if pose is not None:
        import body_metrics  # noqa: PLC0415

        frame = body_metrics.axis_frame(body_metrics.unmirror(pose)[0])
        span = None if frame is None else frame["span"]
    return close_trunk(np.isin(part_map(source, device), _keep_ids()), span, close_frac)