"""Tests for scripts/sam_mask.py.

    venv/Scripts/python.exe scripts/test_sam_mask.py

The geometry, reporting and output-naming checks need no model and no GPU. The ones that call SAM
2.1 need `checkpoints/sam2.1-large` and are reported as SKIPPED without it, because a mask test
that passes because it never ran is worse than no test at all.

Where the bag is on this photo, read off the image with a coordinate grid rather than trusted:
  strap over her right shoulder (image LEFT)   x 652-716,  y 961-1200, with a slider buckle
  strap over her left shoulder (image RIGHT)   x 947-1015, y 1003-1241, mostly under her hair
  bag body hanging at her hip                  x 1139-1250, y 1373-1699
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))

import sam_mask as S  # noqa: E402

PHOTO = ROOT / "temp" / "probes" / "sammask" / "photo.png"
# The uploads folder has been emptied twice this session by something outside the repo, so the test
# photo lives in temp/. To restore it:
#   Copy-Item outputs/uploads/<name>.webp temp/probes/sammask/photo.webp
#   python -c "from PIL import Image; Image.open('temp/probes/sammask/photo.webp')\
#                 .convert('RGB').save('temp/probes/sammask/photo.png')"

STRAP_A = (680, 1075)          # image-left shoulder, the piece with the buckle
STRAP_B = (963, 1080)          # beside her neck, under her hair
BODY = (1205, 1520)            # the bag at her hip
ON_HER = [(1080, 1450), (1010, 1300)]      # her arm, her shirt
ON_SEA = (1350, 1100)

SKIP: list[str] = []


def check(cond: bool, msg: str, fails: list[str]) -> bool:
    if not cond:
        fails.append(msg)
    return bool(cond)


def needs_model() -> bool:
    if (S.SAM_MODEL / "config.json").exists() and PHOTO.exists():
        return True
    SKIP.append("SAM 2.1 checks: need checkpoints/sam2.1-large and temp/probes/sammask/photo.png")
    return False


def model_test(fn):
    """Skip a SAM check cleanly when the checkpoint or the test photo is not there, rather than
    letting it raise - a mask test that passes because it never ran is worse than no test."""
    def wrapper():
        return fn() if needs_model() else []
    wrapper.__name__ = fn.__name__
    return wrapper


# --------------------------------------------------------------------------- no model needed
def test_output_paths() -> list[str]:
    """`--out x/photo_mask.png` must produce exactly that file, not `photo_mask_mask.png`."""
    f = []
    tmp = ROOT / "temp" / "probes" / "sammask"
    a, b = S.output_paths(tmp / "photo_mask.png")
    check(a.name == "photo_mask.png" and b.name == "photo_mask_preview.png",
          f"output_paths('photo_mask.png') -> {a.name}, {b.name}", f)
    c, d = S.output_paths(tmp / "photo.png")
    check(c.name == "photo_mask.png" and d.name == "photo_mask_preview.png",
          f"output_paths('photo.png') -> {c.name}, {d.name}", f)
    e, _ = S.output_paths(tmp / "photo.webp")
    check(e.name == "photo_mask.png", f"the source extension leaked: {e.name}", f)
    return f


def test_drop_small() -> list[str]:
    """Regression: seeding `keep` with all-True kept the BACKGROUND and emptied the mask, which
    silently produced a 99.999%-of-frame union."""
    f = []
    m = np.zeros((200, 200), bool)
    m[20:60, 20:60] = True           # 1600 px, the object
    m[100, 100] = True               # 1 px speck
    m[150, 150] = True               # 1 px speck
    off, n0, p0 = S.drop_small(m, 0)
    check(off.sum() == 1602 and (n0, p0) == (0, 0), f"threshold 0 changed the mask: {off.sum()}", f)
    keep, n, px = S.drop_small(m, 400)
    check(keep.sum() == 1600, f"the object must survive min_component=400, got {keep.sum()} px", f)
    check((n, px) == (2, 2), f"expected 2 specks / 2 px dropped, got {n} / {px}", f)
    check(not (keep & ~m).any(), "drop_small invented pixels that were not in the mask", f)
    check(S.drop_small(m, 10_000)[0].sum() == 0, "a threshold above everything empties the mask", f)
    check(S.drop_small(m, 1600)[0].sum() == 1600, ">= is inclusive at the threshold", f)
    return f


def test_crop_for() -> list[str]:
    """A prompt near an edge is SHIFTED, not clamped, so 1024/side stays the true magnification."""
    f = []
    check(S.crop_for((10, 10, 10, 10), 400, 1440, 1920) == (0, 0, 400, 400),
          f"top-left: {S.crop_for((10, 10, 10, 10), 400, 1440, 1920)}", f)
    check(S.crop_for((1439, 1919, 1439, 1919), 400, 1440, 1920) == (1040, 1520, 1440, 1920),
          f"bottom-right: {S.crop_for((1439, 1919, 1439, 1919), 400, 1440, 1920)}", f)
    check(S.crop_for((700, 900, 700, 900), 640, 1440, 1920) == (380, 580, 1020, 1220),
          f"centred: {S.crop_for((700, 900, 700, 900), 640, 1440, 1920)}", f)
    check(S.crop_for((700, 900, 700, 900), 4000, 1440, 1920) == (0, 0, 1440, 1920),
          "a crop larger than the photo must return the whole photo", f)
    for side in (64, 384, 1024, 2000):
        for pt in ((5, 5), (700, 900), (1439, 1919), (1435, 3), (3, 1917)):
            x0, y0, x1, y1 = S.crop_for((pt[0], pt[1], pt[0], pt[1]), side, 1440, 1920)
            check(0 <= x0 < x1 <= 1440 and 0 <= y0 < y1 <= 1920,
                  f"crop escaped the photo: {pt} side={side} -> {(x0, y0, x1, y1)}", f)
    return f


def test_mask_helpers() -> list[str]:
    f = []
    m = np.zeros((100, 100), bool)
    m[0:10, 0:10] = True
    m[50:55, 50:55] = True
    check(S.components(m) == 2, f"components: {S.components(m)}", f)
    check(S.component_areas(m) == [100, 25], f"areas largest-first: {S.component_areas(m)}", f)
    check(S.mask_box(m) == (0, 0, 54, 54), f"bbox: {S.mask_box(m)}", f)
    check(S.mask_box(np.zeros((5, 5), bool)) is None, "an empty mask has no bbox", f)
    check(S.components(np.zeros((5, 5), bool)) == 0, "an empty mask has no components", f)
    a = np.zeros((10, 10), bool); a[:5] = True
    check(abs(S._mask_iou(a, a) - 1.0) < 1e-9, "IoU of a mask with itself", f)
    check(S._mask_iou(a, ~a) == 0.0, "disjoint masks have IoU 0", f)
    check(S._mask_iou(np.zeros((4, 4), bool), np.zeros((4, 4), bool)) == 0.0,
          "two empty masks must not divide by zero", f)
    return f


def test_dilate_is_outward_only() -> list[str]:
    f = []
    m = np.zeros((100, 100), bool)
    m[40:60, 40:60] = True
    check(S.dilate(m, 0) is m, "grow=0 must be the identity", f)
    grown = S.dilate(m, 5)
    check(grown.sum() > m.sum(), "dilation did not grow the mask", f)
    check(not (m & ~grown).any(), "dilation dropped a pixel of the original mask", f)
    return f


def test_groups() -> list[str]:
    f = []
    g = S._groups([STRAP_B, BODY], [], None, ON_HER)
    check(len(g) == 2, f"two clicks must be two objects, got {len(g)}", f)
    check(g[0][1] == [STRAP_B, *ON_HER], f"negatives must attach to every object: {g[0][1]}", f)
    check(g[0][2] == [1, 0, 0], f"labels: {g[0][2]}", f)
    check(g[1][1] == [BODY, *ON_HER], f"second object: {g[1][1]}", f)
    one = S._groups([STRAP_B, ON_HER[0]], [], [1, 0], [])
    check(len(one) == 1 and one[0][2] == [1, 0], f"--labels must make ONE object: {one}", f)
    boxed = S._groups([], [(10, 10, 20, 20)], None, ON_HER)
    check(len(boxed) == 1 and boxed[0][3] == (10, 10, 20, 20), f"box group: {boxed}", f)
    for kwargs, why in (({"points": [], "boxes": []}, "nothing to segment"),
                        ({"points": [STRAP_B, BODY], "labels": [1]}, "labels")):
        try:
            S._groups(kwargs["points"], kwargs.get("boxes", []), kwargs.get("labels"), [])
        except ValueError as e:
            check(why in str(e), f"wrong message for {why}: {e}", f)
        else:
            f.append(f"{why!r} was accepted")
    return f


def test_report_names_the_thing_that_reveals_an_incomplete_mask() -> list[str]:
    f = []
    W = H = 400
    o1 = S.ObjectMask("point (200,200)", [(200, 200)], [1], None, np.zeros((H, W), bool), [])
    o1.mask[10:60, 10:60] = True
    o1.mask[200:240, 200:240] = True          # a second piece
    o2 = S.ObjectMask("point (300,300)", [(300, 300)], [1], None, np.zeros((H, W), bool), [])
    o2.mask[100:150, 100:150] = True
    r = S.SamMasks(((o1.mask | o2.mask) * 255).astype(np.uint8), [o1, o2], (W, H), 1.5)
    lines: list[str] = []
    r.report(log=lines.append)
    out = "\n".join(lines)
    check("3 components" in out, f"union of two objects that do not touch is 3 pieces:\n{out}", f)
    check("piece sizes" in out, "the report must print piece SIZES, not just the count:\n" + out, f)
    check("1 component" in out, f"a single-piece object must say so:\n{out}", f)
    check("1.5s" in out, f"the timing must be reported:\n{out}", f)
    check("2,500 px" in out or "2500 px" in out, f"per-object pixel count missing:\n{out}", f)
    return f


def test_result_is_array_like() -> list[str]:
    f = []
    r = S.SamMasks(np.array([[0, 255]], np.uint8), [], (2, 1))
    check(np.asarray(r).shape == (1, 2), "np.asarray(result) must give the mask", f)
    check(np.asarray(r, bool).tolist() == [[False, True]], "dtype= must work", f)
    check(r.as_image().mode == "L",
          f"the mask PNG must be 8-bit greyscale, got {r.as_image().mode}", f)
    return f


def test_preview_marks_the_prompts() -> list[str]:
    f = []
    photo = Image.new("RGB", (400, 400), (30, 60, 90))
    o = S.ObjectMask("p", [(100, 120)], [1], None, np.zeros((400, 400), bool), [])
    o.mask[100:140, 90:130] = True
    vis = np.asarray(S.preview(photo, o.mask, [o]).convert("RGB"))
    check(vis[120, 100, 1] > 150 and vis[120, 100, 0] < 100,
          f"no green crosshair on the positive point: {vis[120, 100]}", f)
    # 45% red over this dark blue is (131,33,49), so the test is "red-dominant", not "red".
    r_, g_, b_ = (int(v) for v in vis[105, 125])
    check(r_ > 100 and r_ > 2 * g_ and r_ > 2 * b_,
          f"the mask is not tinted red: {vis[105, 125]}", f)
    # as_binary exists because bool > 127 is all-False: numpy compares bool as 0/1. ObjectMask.mask
    # is bool, so a preview built from one without that step is silently untinted.
    check(S.as_binary(np.array([[True, False]])).tolist() == [[1, 0]], "bool mask", f)
    check(S.as_binary(np.array([[0, 255]], np.uint8)).tolist() == [[0, 1]], "0/255 mask", f)
    check(S.as_binary(np.array([[0, 200]], np.uint8)).tolist() == [[0, 1]], "grey mask", f)
    check(int(vis[5, 5, 2]) > 80, f"outside the mask the photo must be untouched: {vis[5, 5]}", f)
    neg = S.ObjectMask("n", [(250, 250)], [0], None, np.zeros((400, 400), bool), [])
    vis2 = np.asarray(S.preview(photo, np.zeros((400, 400), bool), [neg]).convert("RGB"))
    check(vis2[250, 250, 2] > 150 and vis2[250, 250, 1] > 100,
          f"negative points must be drawn blue, not green: {vis2[250, 250]}", f)
    return f


# --------------------------------------------------------------------------- needs SAM 2.1
@model_test
def test_point_prompt() -> list[str]:
    f = []
    photo = Image.open(PHOTO).convert("RGB")
    r = S.sam_mask(photo, points=[BODY], scales=(640,), sam=S.Sam2("cpu"))
    check(r.mask.shape == (photo.size[1], photo.size[0]),
          f"mask must be the photo's own resolution, got {r.mask.shape}", f)
    check(set(np.unique(r.mask)) <= {0, 255},
          f"remove_object.py thresholds at 127, so only 0/255: {np.unique(r.mask)}", f)
    check(r.mask[1520, 1205] == 255, "the clicked pixel must be inside the mask", f)
    check(0 < float((r.mask > 127).mean()) < 0.05,
          f"a bag is not {float((r.mask > 127).mean()):.1%} of the frame", f)
    return f


@model_test
def test_two_clicks_two_objects_unioned() -> list[str]:
    f = []
    photo = Image.open(PHOTO).convert("RGB")
    r = S.sam_mask(photo, points=[STRAP_A, STRAP_B, BODY], scales=(640,), sam=S.Sam2("cpu"))
    check(len(r.objects) == 3, f"expected 3 objects, got {len(r.objects)}", f)
    for name, (x, y) in (("strap A", STRAP_A), ("strap B", STRAP_B), ("body", BODY)):
        check(r.mask[y, x] == 255, f"{name} at ({x},{y}) is not in the unioned mask", f)
    return f


@model_test
def test_a_bag_is_more_than_one_piece() -> list[str]:
    """The specific claim the coverage report exists to make, checked on this photo."""
    f = []
    photo = Image.open(PHOTO).convert("RGB")
    r = S.sam_mask(photo, points=[STRAP_B, BODY], scales=S.DEFAULT_SCALES, sam=S.Sam2("cpu"))
    check(len(r.objects) == 2, f"expected 2 objects, got {len(r.objects)}", f)
    check(r.objects[0].n_components() >= 2,
          f"her hair crosses the strap, so it cannot be one piece: got "
          f"{r.objects[0].n_components()}", f)
    frac = float((r.mask > 127).mean())
    check(frac < 0.03, f"a bag should not be {frac:.1%} of the frame", f)
    return f


@model_test
def test_the_mask_is_on_the_bag_and_nowhere_else() -> list[str]:
    """The regression that makes this module necessary: a plausible mask in the wrong place.
    Asserts the strap and body ARE covered and that her face, the sea and the beach are NOT."""
    f = []
    photo = Image.open(PHOTO).convert("RGB")
    r = S.sam_mask(photo, points=[STRAP_A, STRAP_B, BODY], scales=S.DEFAULT_SCALES,
                   min_component=400, sam=S.Sam2("cpu"))
    m = r.mask > 127
    # Her hair crosses the strap at y~1140, below which the column is hair (rgb 15,3,5) and then
    # her white shirt (149,149,149) - so only the visible run y 1010-1130 can be demanded.
    missing = [(y, 963) for y in range(1010, 1131, 10) if not m[y, 963]]
    check(not missing, f"the visible strap beside her neck is not masked: {missing}", f)
    for name, sl in (("her face", (slice(300, 950), slice(600, 1000))),
                     ("the sea and sky", (slice(0, 900), slice(0, 1440))),
                     ("the beach foreground", (slice(1600, 1920), slice(200, 600)))):
        check(not m[sl].any(), f"{name} is inside the mask", f)
    check(m[1520, 1205], "the bag body must be in the mask", f)
    return f


@model_test
def test_negative_points_exclude() -> list[str]:
    f = []
    photo = Image.open(PHOTO).convert("RGB")
    r = S.sam_mask(photo, points=[BODY], negatives=[*ON_HER, ON_SEA], scales=(640,),
                   sam=S.Sam2("cpu"))
    m = r.mask > 127
    check(not m[1450, 1080], "the negative point on her arm must stay out", f)
    check(not m[1100, 1350], "the negative point on the sea must stay out", f)
    check(m[1520, 1205], "the positive point must still be in", f)
    return f


@model_test
def test_box_prompt_without_points() -> list[str]:
    """A prompt with no points must go out as input_boxes alone: an empty point list is measured
    as 3 levels deep and the processor raises."""
    f = []
    photo = Image.open(PHOTO).convert("RGB")
    r = S.sam_mask(photo, boxes=[(1130, 1360, 1260, 1710)], scales=(640,), sam=S.Sam2("cpu"))
    check(r.mask[1520, 1205] == 255, "a box prompt did not cover the bag", f)
    check(float((r.mask > 127).mean()) < 0.05, "a box prompt swallowed the frame", f)
    check(len(r.objects[0].scales) == 1, "one crop size means one ScaleRun", f)
    return f


@model_test
def test_box_scales_the_sweep_up_to_fit_itself() -> list[str]:
    """A 900 px box cannot be segmented from a 384 px crop; the sweep must grow to cover it."""
    f = []
    photo = Image.open(PHOTO).convert("RGB")
    wide = (100, 100, 1000, 400)
    r = S.sam_mask(photo, boxes=[wide], scales=(384, 640), sam=S.Sam2("cpu"))
    sides = [x.side for x in r.objects[0].scales]
    check(min(sides) >= int(900 * 1.7), f"the sweep did not grow past the box: {sides}", f)
    return f


@model_test
def test_multi_scale_recovers_what_one_crop_missed() -> list[str]:
    """The reason the sweep exists. On the bag body with negatives, the 384 px crop returns
    9,491 px in 6 pieces and the 640 px crop 15,307 px in 1 - the tight crop genuinely misses."""
    f = []
    photo = Image.open(PHOTO).convert("RGB")
    sam = S.Sam2("cpu")
    kw = dict(points=[BODY], negatives=[*ON_HER, ON_SEA], sam=sam)
    tight = int((S.sam_mask(photo, scales=(384,), **kw).mask > 127).sum())
    wide = int((S.sam_mask(photo, scales=(640,), **kw).mask > 127).sum())
    both = S.sam_mask(photo, scales=(384, 640), **kw)
    check(tight < wide,
          f"the wide crop should find more bag than the tight one: {tight} vs {wide}", f)
    union = int((both.mask > 127).sum())
    check(union >= wide * 0.95, f"the union lost the wide crop's finding: {union} < {wide}", f)
    # The exact counts move by a pixel or two between CPU and CUDA, so they are pinned loosely.
    check(abs(tight - 9491) <= 8 and abs(wide - 15307) <= 8,
          f"the measured numbers moved a lot: tight={tight} (was 9491), wide={wide} (was 15307)", f)
    return f


@model_test
def test_scales_report_their_magnification_and_contribution() -> list[str]:
    f = []
    photo = Image.open(PHOTO).convert("RGB")
    r = S.sam_mask(photo, points=[BODY], scales=(384, 1024), sam=S.Sam2("cpu"))
    runs = r.objects[0].scales
    check([x.side for x in runs] == [384, 1024], f"scales: {[x.side for x in runs]}", f)
    check(abs(runs[0].magnification - 1024 / 384) < 1e-3,
          f"magnification: {runs[0].magnification}", f)
    check(runs[0].agreement is None,
          "the tightest crop has nothing to agree with, so it takes SAM's own choice", f)
    check(runs[1].agreement is not None, "a wider crop must report what it agreed with", f)
    check(sum(x.new_pixels for x in runs) >= r.objects[0].pixels * 0.99,
          "new_pixels must account for the whole union", f)
    return f


@model_test
def test_max_fraction_rejects_a_runaway_crop() -> list[str]:
    """SAM offers a whole-person candidate for a strap click; it must never reach the union."""
    f = []
    photo = Image.open(PHOTO).convert("RGB")
    sam = S.Sam2("cpu")
    r = S.sam_mask(photo, points=[STRAP_B], scales=(1024,), max_fraction=0.05, sam=sam)
    check(float((r.mask > 127).mean()) <= 0.05,
          f"max_fraction did not hold: {(r.mask > 127).mean():.1%}", f)
    if all(x.rejected for x in r.objects[0].scales):
        try:
            S.sam_mask(photo, points=[STRAP_B], scales=(1024,), max_fraction=1e-6, sam=sam)
        except ValueError as e:
            check("every crop size was rejected" in str(e), f"unhelpful message: {e}", f)
        else:
            f.append("a mask made entirely of rejected crops should raise, not return empty")
    return f


@model_test
def test_min_agreement_rejects_a_crop_that_found_something_else() -> list[str]:
    f = []
    photo = Image.open(PHOTO).convert("RGB")
    sam = S.Sam2("cpu")
    r = S.sam_mask(photo, points=[BODY], scales=(384, 1024), min_agreement=0.99999, sam=sam)
    rejected = [x for x in r.objects[0].scales if x.rejected]
    check(rejected, "an impossible agreement threshold should reject the wider crops", f)
    check(all("agrees" in (x.rejected or "") for x in rejected),
          f"the rejection should say why: {[x.rejected for x in rejected]}", f)
    return f


@model_test
def test_combine_largest() -> list[str]:
    f = []
    photo = Image.open(PHOTO).convert("RGB")
    sam = S.Sam2("cpu")
    u = S.sam_mask(photo, points=[BODY], scales=(384, 640, 1024), sam=sam)
    l = S.sam_mask(photo, points=[BODY], scales=(384, 640, 1024), combine="largest", sam=sam)
    lu, ln = int((l.mask > 127).sum()), int((u.mask > 127).sum())
    check(0 < lu <= ln, f"largest should be a non-empty subset of union: {lu} vs {ln}", f)
    try:
        S.sam_mask(photo, points=[BODY], scales=(640,), combine="mean", sam=sam)
    except ValueError as e:
        check("union" in str(e), f"unhelpful message: {e}", f)
    else:
        f.append("combine='mean' should be refused")
    return f


@model_test
def test_grow() -> list[str]:
    f = []
    photo = Image.open(PHOTO).convert("RGB")
    sam = S.Sam2("cpu")
    a = S.sam_mask(photo, points=[BODY], scales=(640,), sam=sam)
    b = S.sam_mask(photo, points=[BODY], scales=(640,), grow=12, sam=sam)
    am, bm = a.mask > 127, b.mask > 127
    check(not (am & ~bm).any(), "grow dropped a pixel of the original mask", f)
    check(int((bm & ~am).sum()) > 0, "grow added nothing", f)
    return f


@model_test
def test_min_component_end_to_end() -> list[str]:
    f = []
    photo = Image.open(PHOTO).convert("RGB")
    sam = S.Sam2("cpu")
    keep = S.sam_mask(photo, points=[STRAP_B, BODY], scales=(640,), sam=sam)
    tidy = S.sam_mask(photo, points=[STRAP_B, BODY], scales=(640,), min_component=5000, sam=sam)
    check(tidy.dropped > 0, "a 5000 px threshold on this mask should drop something", f)
    check(int((tidy.mask > 127).sum()) < int((keep.mask > 127).sum()),
          "min_component did not shrink the mask", f)
    frac = float((tidy.mask > 127).mean())
    check(frac < 0.99,
          f"min_component produced a {frac:.3%} mask - that is the inverted-keep bug", f)
    return f


@model_test
def test_out_of_frame_prompts_are_refused() -> list[str]:
    f = []
    photo = Image.open(PHOTO).convert("RGB")
    sam = S.Sam2("cpu")
    for kw, want in (({"points": [(2000, 100)]}, "outside"),
                     ({"boxes": [(100, 100, 2000, 200)]}, "not inside"),
                     ({"points": [(10, 10)], "labels": [1, 0]}, "labels")):
        try:
            S.sam_mask(photo, scales=(384,), sam=sam, **kw)
        except ValueError as e:
            check(want in str(e), f"wrong message for {kw}: {e}", f)
        else:
            f.append(f"{kw} was accepted")
    try:
        S.sam_mask(photo, scales=(384,), sam=sam)
    except ValueError as e:
        check("nothing to segment" in str(e), f"unhelpful message: {e}", f)
    else:
        f.append("an empty prompt should raise")
    return f


@model_test
def test_written_files_satisfy_the_remove_object_contract() -> list[str]:
    """remove_object.py's load_or_make_mask does exactly this and nothing else:
        Image.open(p).convert("L"); if m.size != img.size: resize NEAREST; count(arr > 127)
    """
    f = []
    photo = Image.open(PHOTO).convert("RGB")
    r = S.sam_mask(photo, points=[BODY], scales=(640,), sam=S.Sam2("cpu"))
    tmp = ROOT / "temp" / "probes" / "sammask" / "_contract_mask.png"
    mp, pp = S.write_outputs(r, photo, tmp, log=lambda *a: None)
    try:
        check(mp.exists() and pp.exists(), f"nothing written: {mp}", f)
        check(mp.name == "_contract_mask.png", f"unexpected name: {mp.name}", f)
        check(pp.name == "_contract_mask_preview.png", f"unexpected preview name: {pp.name}", f)
        m = Image.open(mp).convert("L")
        check(m.mode == "L", f"mode: {m.mode}", f)
        check(m.size == photo.size,
              f"size {m.size} != photo {photo.size}, so remove_object would NEAREST-resize it", f)
        arr = np.asarray(m)
        check(set(np.unique(arr)) <= {0, 255}, f"values: {np.unique(arr)}", f)
        check(int((arr > 127).sum()) == int((r.mask > 127).sum()) > 0,
              "the round trip lost pixels", f)
        check(Image.open(pp).size == photo.size, "the preview must be the photo's size", f)
    finally:
        for p in (mp, pp):
            p.unlink(missing_ok=True)
    return f


def main() -> int:
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_") and callable(v)]
    failures: list[str] = []
    for t in tests:
        try:
            got = t()
        except Exception as e:                      # a test that raises has failed, not crashed out
            got = [f"{t.__name__} raised {type(e).__name__}: {e}"]
        print(f"{'FAIL' if got else 'ok  '} {t.__name__}"
              + (f"  ({len(got)} failure(s))" if got else ""))
        failures += got
    print()
    for s in SKIP:
        print("SKIPPED:", s)
    print(f"\n{len(tests)} checks, FAILURES: {len(failures)}")
    for f in failures:
        print("  -", f)
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
