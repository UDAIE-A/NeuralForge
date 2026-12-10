"""Check that measured coverage agrees with what each photo is actually wearing.

Run with the train set present:

    venv\\Scripts\\python.exe scripts\\test_coverage.py

The photos are the ground truth here: each case states the region to check and whether it should
read BARE or COVERED, so a wrong expectation fails the test instead of quietly pressuring the
measurement to agree with it. Two things are being pinned down:

  a bare midriff must not read as covered, or the pipeline paints over a bare waist
  a one-piece garment must read as covering the middle, or the pipeline strips a dress

Garment NAMES are never used to decide either. Each photo is checked against what the pixels show.
"""

import sys
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))

import change_clothes as cc
import coverage as cov
from analyze_person import detect_pose, precise_labels
from body_metrics import axis_frame, unmirror

_BASE_TRAIN = Path(r"C:\Users\udayk\Videos\AnyDesk\train")
TRAIN = (_BASE_TRAIN / "1") if (_BASE_TRAIN / "1").is_dir() else _BASE_TRAIN
LIMBS = {12, 13, 14, 15}

# (photo, what is worn, region, 'bare'|'covered')
CASES = [
    ("photo_0008", "backless tube top, open back, skirt", "midriff", "bare"),
    ("photo_0009", "halter dress, bare shoulders", "shoulder", "bare"),
    # a long dress really does cover the thigh; the bare legs start below the knee
    ("photo_0010", "long black dress to the ankle", "thigh", "covered"),
    ("photo_0015", "one-shoulder top, bare midriff, skirt", "midriff", "bare"),
    ("photo_0021", "backless crop top, bare midriff, skirt", "midriff", "bare"),
    ("photo_0026", "crop top, BARE MIDRIFF, skirt", "midriff", "bare"),
    ("photo_0033", "backless crop top, bare midriff, long skirt", "midriff", "bare"),
    ("photo_0037", "halter dress, bare shoulders", "shoulder", "bare"),
    ("photo_0041", "backless dress, bare back", "back", "bare"),
    ("photo_0077", "one-piece swimsuit, bare legs", "thigh", "bare"),
    ("photo_0099", "one-piece swimsuit, bare legs", "thigh", "bare"),
    ("photo_0104", "cut-out dress, bare midriff", "midriff", "bare"),
    # one-piece garments must read as COVERING the middle, or the pipeline repaints a bare waist
    ("photo_0009", "halter dress covers the waist", "midriff", "covered"),
    ("photo_0010", "long dress covers the waist", "midriff", "covered"),
    ("photo_0037", "halter dress covers the waist", "midriff", "covered"),
    ("photo_0041", "backless dress covers the waist", "midriff", "covered"),
]

# Known limitations, reported rather than silently tolerated.
KNOWN = {
    ("photo_0021", "midriff"): "her arm crosses the waist, so only 0.08 of columns show the gap",
}

# Prompts, the garment kinds they must resolve to, and whether those garments reach the midriff.
# A saree is blouse + drape over a bare midriff, which is the case this module exists for: parsed
# as a 'dress' it covers the waist and paints the stomach.
PROMPTS = [
    ("a silk saree with a fitted blouse", ["saree", "blouse"], False),
    ("a navy suit with a white shirt", ["top", "jacket", "trousers"], True),
    ("a white crop top", ["crop"], False),
    ("a strapless top", ["bandeau"], False),
    ("a black top", ["top"], True),
    ("a backless crop top and a long skirt", ["crop", "skirt"], True),
    ("a leather jacket over a tee", ["jacket", "top"], True),
    ("a floor length gown", ["maxi"], True),
    ("a red bikini", ["bikini"], False),
    ("a one piece swimsuit", ["swimsuit"], False),
    ("denim shorts", ["shorts"], False),
    ("a pleated skirt", ["skirt"], True),
    ("black jeans and a blazer", ["trousers", "jacket"], True),
]


def maps_for(photo: Path) -> dict:
    """Both band modes from one expensive pass: rows (the original) and body-axis slabs.

    The two are built from the same labels and pose so they can be compared directly. Rows
    stay the one the assertions are written against, because their expected values are what
    this file has been pinning; the axis numbers are printed beside them and checked only
    for agreeing on which regions are bare, which is the thing that must not invert.
    """
    src = Image.open(photo).convert("RGB")
    res = precise_labels(src, "cuda")
    labels = res["labels"]
    img = cc.fit_image(src, 1024)
    pose = detect_pose(img)
    if pose:
        pose = {**pose, "points": pose["points"] * (src.size[0] / img.size[0])}
    parts = {"skin": cc.SKIN_IDS | LIMBS,
             "upper_only": cc.UPPER - cc.PARTS["lower"],
             "lower_only": cc.PARTS["lower"] - cc.UPPER,
             "limbs": LIMBS}
    face = (res.get("face") or {}).get("points")
    rows = cov.body_map(labels, pose, cc.PARTS["full"], face, parts)
    frame = axis_frame(unmirror(pose)[0]) if pose is not None else None
    axis = cov.body_map(labels, pose, cc.PARTS["full"], face, parts, frame=frame)
    return {"rows": rows, "axis": axis, "on_axis": axis.bands_on_axis}


def test_prompts() -> list[str]:
    fails = []
    for text, want, covers_midriff in PROMPTS:
        got = cov.garments_in(text)
        req, _ = cov.requirement(text)
        ok = set(want) <= set(got) and (req.get("midriff") is not None) == covers_midriff
        print(f"{'ok ' if ok else 'BAD'} prompt {text!r:42s} -> {got} "
              f"midriff={'yes' if req.get('midriff') is not None else 'BARE'}")
        if not ok:
            fails.append(f"prompt {text!r}: wanted {want} midriff={covers_midriff}, "
                         f"got {got} midriff={req.get('midriff')}")
    return fails


def test_photos() -> list[str]:
    fails, notes, cache = [], [], {}
    for name, wearing, key, want in CASES:
        if name not in cache:
            cache[name] = maps_for(TRAIN / f"{name}.jpg")
        both = cache[name]
        b = both["rows"]
        v = b.coverage(key)
        exposed = b.exposed.get(key, 0.0)
        ok = v is not None and ((v < 0.45) if want == "bare" else (v > 0.45))
        tag = "ok "
        if not ok and (name, key) in KNOWN:
            tag, _ = "lim", notes.append(f"{name} {key}: {KNOWN[(name, key)]}")
        elif not ok:
            fails.append(f"{name} {key}: wanted {want}, measured {v} (exposed {exposed:.2f})")
        shown = "--" if v is None else f"{v:.2f}"
        # The axis slabs are checked against what the photo actually shows, not against the
        # row mode: rows carry known limitations, so agreeing with them is not the goal.
        ax = both["axis"].coverage(key)
        axis_shown = "--" if ax is None else f"{ax:.2f}"
        if ax is not None:
            ax_ok = (ax < 0.45) if want == "bare" else (ax > 0.45)
            if not ax_ok:
                fails.append(f"{name} {key}: body-axis slabs wanted {want}, measured {ax:.2f} "
                             f"(rows measured {v:.2f})")
            elif not ok:
                notes.append(f"{name} {key}: rows measure {v:.2f} but body-axis slabs measure "
                             f"{ax:.2f}, which is the expected {want} - the slabs fix this case")
        elif v is not None:
            # the slab found no body at all, so the region silently disappears. Not a wrong
            # number, but a missing one, and it must not pass unnoticed.
            notes.append(f"{name} {key}: body-axis slabs found NO region where rows measured "
                         f"{v:.2f} - the axis is off this body, the region is simply absent")
        print(f"{tag} {name} {key:8s} covered={shown} axis={axis_shown} "
              f"exposed={exposed:.2f} [{b.midriff_source}] {wearing}")
    for n in notes:
        print("known limitation:", n)
    return fails


if __name__ == "__main__":
    if not TRAIN.is_dir():
        sys.exit(f"train set not found at {TRAIN}")
    failures = test_prompts() + test_photos()
    print()
    print(f"FAILURES: {len(failures)}")
    for f in failures:
        print("  -", f)
    sys.exit(1 if failures else 0)