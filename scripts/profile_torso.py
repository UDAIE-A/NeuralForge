"""Print the torso width profile for a photo: is there a waist in it at all?

    venv/Scripts/python.exe scripts/profile_torso.py photo.jpg
    venv/Scripts/python.exe scripts/profile_torso.py --analysis outputs/train_analysis
    venv/Scripts/python.exe scripts/profile_torso.py photo.jpg --parser segformer

`measure()` reads the waist as the narrowest breadth near 0.68 of the shoulder-to-hip span, and
that only means something if the torso actually has a waist there. This prints the profile so you
can see, rather than assume:

    photo_0009   ... 451 443 434 430 421 413 404 404 408 417 434 460 ...   a dip that comes back up
    photo_0008   ... 583 568 552 547 542 542 542 537 542 542 547 547 ...   a straight tube

photo_0009 has a waist. photo_0008 flattens at 537-547 for ten samples and never recovers - it is a
tube top, and "the minimum" there is a matter of noise at the 2% level, which is more than enough to
decide which side of the taxonomy's 0.85 boundary the person falls on. Reading those two rows as the
same kind of measurement is the mistake this exists to catch.

Measured on the 12 photos in `outputs/train_analysis`, the minimum is **never** a one-sample spike, so
smoothing the profile would change nothing. The fault is a long flat stretch, not a spike.

    --parser segformer (default) profiles the clothed form, target "fit"
    --parser sapiens   profiles the body via Sapiens, target "body" (CC-BY-NC-4.0, non-commercial)
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
from body_metrics import (  # noqa: E402
    HALF_BAND, PLATEAU_TOL, WAIST_FRAC, axis_frame, breadth, measure_body, pose_from_report,
    silhouette_mask, unmirror,
)

ROOT = Path(__file__).resolve().parent.parent
FRACS = np.round(np.arange(0.50, 0.96, 0.02), 3)
TRAIN = Path(r"C:\Users\udayk\Videos\AnyDesk\train")


def profile(mask: np.ndarray, frame: dict) -> tuple[list[float], list[int]]:
    """Breadth and run count at each fraction of the span, along the body's own axis."""
    up, across, span = frame["up"], frame["across"], frame["span"]
    widths: list[float] = []
    runs: list[int] = []
    for f in FRACS:
        b = breadth(mask, frame["shoulder_mid"] - up * (float(f) * span), across, span * 1.2)
        widths.append(b["span"] if b else float("nan"))
        runs.append(b["groups"] if b else 0)
    return widths, runs


def report(name: str, mask: np.ndarray, pose: dict, frame: dict, note: str) -> None:
    widths, runs = profile(mask, frame)
    w = np.array(widths, float)
    lo = int(np.argmin(np.abs(FRACS - (WAIST_FRAC - HALF_BAND))))
    hi = int(np.argmin(np.abs(FRACS - (WAIST_FRAC + HALF_BAND))))
    band = w[lo:hi + 1]

    finite = np.isfinite(w)
    gmin = float(np.nanmin(w))
    tol = PLATEAU_TOL * max(gmin, 1.0)
    tied = np.flatnonzero(np.abs(w - gmin) <= tol)
    span_of_plateau = float(FRACS[tied[-1]] - FRACS[tied[0]]) if len(tied) else 0.0

    # A waist is a DIP: it narrows and then comes back up. Two things are not a waist, and both
    # show up on real photos - a torso that is simply flat, and one that narrows monotonically
    # all the way down (a cone, or a skirt, not a body). Testing only for a narrow plateau misses
    # the second, which is why the recovery check below exists.
    i = int(np.nanargmin(band))
    k_frac = float(FRACS[lo + i])
    ahead = FRACS[np.argmin(np.abs(FRACS - min(0.98, k_frac + 0.10)))]
    j = int(np.argmin(np.abs(FRACS - ahead)))
    recovery = (w[j] / gmin) if (j != lo + i and np.isfinite(w[j]) and gmin > 0) else float("inf")

    if span_of_plateau >= 2 * HALF_BAND:
        verdict = "NO RESOLVABLE WAIST - flat across the whole band, so 'the minimum' is noise"
    elif recovery < 1.05:
        verdict = (f"NO WAIST - it narrows to the end and never recovers (x{recovery:.2f}), so this "
                   "is a cone or a garment, not a waist")
    else:
        verdict = (f"a dip that recovers (x{recovery:.2f}) - a waist, or something meant to be one")

    split = [g for g in runs if g > 1]
    if split:
        verdict += f" | {len(split)} sample(s) cross more than one object, so read this with care"

    print(f"\n{name}  span={frame['span']:.0f}px  {note}")
    print("  f      " + " ".join(f"{f:5.2f}" for f in FRACS))
    print("  width  " + " ".join(f"{x:5.0f}" if np.isfinite(x) else "    -" for x in w))
    print("  runs   " + " ".join(f"{g:5d}" for g in runs))
    print(f"  argmin f={k_frac:.2f} width={band[i]:.0f} | plateau {len(tied)} samples over "
          f"{span_of_plateau:.2f} of the span | floor {gmin:.0f}px")
    print(f"  -> {verdict}")


def one_from_analysis(folder: Path, parser: str) -> None:
    report_path = folder / "report.json"
    pose = pose_from_report(json.loads(report_path.read_text(encoding="utf-8")))
    pose = unmirror(pose)[0]
    frame = axis_frame(pose)
    if frame is None:
        print(f"{folder.name}: no usable pose")
        return
    if parser == "sapiens":
        src = next((TRAIN / f"{folder.name}{ext}" for ext in (".jpg", ".jpeg", ".png")
                    if (TRAIN / f"{folder.name}{ext}").exists()), None)
        if src is None:
            print(f"{folder.name}: no source photo in {TRAIN}, cannot build a Sapiens mask")
            return
        from body_mask_sapiens import body_mask  # noqa: PLC0415  (4.5 GB, must not load on import)
        report(folder.name, body_mask(src, pose), pose, frame, "sapiens body mask")
        return
    labels = np.asarray(Image.open(folder / "labels.png"))
    hands_path = folder / "masks" / "hands.png"
    hands = np.asarray(Image.open(hands_path)) > 127 if hands_path.exists() else None
    report(folder.name, silhouette_mask(labels, hands), pose, frame, "clothed silhouette")


def one_from_photo(photo: Path, device: str) -> None:
    from analyze_person import detect_pose, precise_labels  # noqa: PLC0415

    src = Image.open(photo).convert("RGB")
    pose = detect_pose(src)
    if pose is None:
        print(f"{photo.name}: no pose detected")
        return
    frame = axis_frame(unmirror(pose)[0])
    if frame is None:
        print(f"{photo.name}: shoulders or hips not visible")
        return
    m = measure_body(src, pose, target="body", device=device)
    if not m.get("usable"):
        print(f"{photo.name}: refused as a body - {'; '.join(m.get('violations', []))}")
        return
    report(photo.name, None, pose, frame, f"measured s/w/h {m['shoulder']:.0f}/{m['waist']:.0f}/"
          f"{m['hip']:.0f} waist/hip {m['waist_over_hip']} ({m['waist_over_hip_range']})")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("image", nargs="?", type=Path, help="a photo; measured with Sapiens as a body")
    ap.add_argument("--analysis", type=Path, default=None,
                    help="folder of analyze_person output dirs (photo_0026/ ...) to profile instead")
    ap.add_argument("--parser", choices=["segformer", "sapiens"], default="segformer",
                    help="segformer profiles the clothed form (default); sapiens the body")
    ap.add_argument("--device", choices=["auto", "cuda", "cpu"], default="auto")
    args = ap.parse_args()

    if args.analysis:
        folders = sorted(p for p in args.analysis.iterdir() if (p / "report.json").exists())
        if not folders:
            print(f"no analyze_person output under {args.analysis}")
            return 1
        print(f"fraction of the shoulder->hip span; band {WAIST_FRAC - HALF_BAND:.2f}"
              f"..{WAIST_FRAC + HALF_BAND:.2f}, plateau tolerance {PLATEAU_TOL:.0%}")
        for folder in folders:
            one_from_analysis(folder, args.parser)
        return 0
    if args.image is None:
        ap.error("give a photo, or --analysis <dir>")
    if not args.image.exists():
        print(f"no such photo: {args.image}")
        return 1
    one_from_photo(args.image, args.device)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
