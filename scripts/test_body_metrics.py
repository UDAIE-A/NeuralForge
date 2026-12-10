"""Are the body measurements actually right? Ground truth, then the real photos.

    venv/Scripts/python.exe scripts/test_body_metrics.py
    venv/Scripts/python.exe scripts/test_body_metrics.py --analysis outputs/train_analysis

The synthetic tests build bodies whose shoulder / waist / hip widths are known exactly,
so they can fail on a real bug. The photo run then re-measures every saved analysis and
prints the anatomy violations instead of asserting, because those are the numbers the
rest of the system has to trust - they need reading, not a pass mark.

The one thing asserted on a real photograph is the whole point of `body_mask_sapiens.py`:
a mask built from Meta Sapiens' 28 body parts measures a body, and the clothes parser's
silhouette handed to the same target does not. That check needs the Sapiens checkpoint and
the source JPEGs; when either is missing it prints `skip` and says which, rather than
counting as a pass. `--no-sapiens` turns it off, `--sapiens` adds the column to the table.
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
    HALF_BAND, HIP_FRAC, PLATEAU_TOL, SHOULDER_FRAC, WAIST_FRAC, axis_frame, body_licence,
    body_shape, breadth, is_mirrored, measure, measure_body, pose_from_report, ratio_range,
    shoulder_tilt_deg, silhouette_mask, unmirror,
)
from change_clothes import LABELS  # noqa: E402  (one label map, shared with the analyzer)

ROOT = Path(__file__).resolve().parent.parent
TRAIN_JPEGS = Path(r"C:\Users\udayk\Videos\AnyDesk\train")
FAILS: list[str] = []
SKIPS: list[str] = []


def check(name: str, got: float, want: float, tol: float = 0.02) -> None:
    ok = abs(got - want) <= tol * want
    print(f"  {'ok  ' if ok else 'FAIL'} {name}: got {got:.1f}, want {want:.1f} (+-{tol:.0%})")
    if not ok:
        FAILS.append(name)


def expect(name: str, cond: bool, detail: str = "") -> None:
    print(f"  {'ok  ' if cond else 'FAIL'} {name}{(' - ' + detail) if detail else ''}")
    if not cond:
        FAILS.append(name)


def skip(name: str, why: str) -> None:
    """Not a pass and not a failure - the thing needed to run this check is not on the machine."""
    print(f"  skip {name} - {why}")
    SKIPS.append(name)


# ---------------------------------------------------------------- synthetic bodies

def width_profile(f: np.ndarray, shoulder: float, waist: float, hip: float) -> np.ndarray:
    """Breadth at each point along the shoulder->hip span, for a known-shape body."""
    w = np.full(f.shape, hip, float)
    w = np.where(f >= 0.88, hip, w)
    w = np.where((f >= 0.76) & (f < 0.88), waist + (hip - waist) * (f - 0.76) / 0.12, w)
    w = np.where((f >= 0.60) & (f < 0.76), waist, w)
    w = np.where((f >= 0.10) & (f < 0.60), shoulder + (waist - shoulder) * (f - 0.10) / 0.50, w)
    return np.where(f < 0.10, shoulder, w)


def synthetic_body(shoulder: float, waist: float, hip: float, span: float = 500.0,
                   centre: tuple[float, float] = (400.0, 200.0),
                   tilt_deg: float = 0.0, leg_gap: float = 0.0) -> tuple[np.ndarray, dict]:
    """A body of exactly these breadths, optionally leaning, optionally with a leg gap.

    `centre` is the shoulder midpoint and `span` the shoulder-to-hip distance, matching
    what `measure()` reads off the pose, so the truth and the measurement share one frame.
    """
    top = np.array(centre, float)
    down = np.array([np.sin(np.deg2rad(tilt_deg)), np.cos(np.deg2rad(tilt_deg))])
    across = np.array([down[1], -down[0]])

    size = int(span * 2.6)
    yy, xx = np.mgrid[0:size, 0:size].astype(float)
    rel = np.stack([xx - top[0], yy - top[1]], -1)
    f = (rel @ down) / span              # 0 at the shoulder line, 1 at the hip joints
    lateral = rel @ across

    body = (f >= 0.0) & (f <= 1.0) & (np.abs(lateral) <= width_profile(f, shoulder, waist, hip) / 2)
    if leg_gap > 0:                      # punch a gap between the legs, across the hip band
        body &= ~((f > 0.86) & (np.abs(lateral) < leg_gap / 2))

    # Landmark 11 is the subject's LEFT shoulder, which is the right of the image for
    # someone facing the camera - so 11 sits at +x and the shoulder line reads ~0 deg.
    pose = {"points": np.zeros((33, 2), float), "visibility": np.ones(33),
            "in_frame": np.ones(33, bool)}
    for idx, sign in ((11, 1), (12, -1)):
        pose["points"][idx] = top + across * (sign * shoulder / 2)
    for idx, sign in ((23, 1), (24, -1)):
        pose["points"][idx] = top + down * span + across * (sign * hip / 2)
    return body, pose


def flat_torso_body(width: float = 540.0, span: float = 500.0, jitter: float = 0.006,
                    centre: tuple[float, float] = (400.0, 200.0)) -> tuple[np.ndarray, dict]:
    """A torso with no waist in it: a straight tube whose width wanders by `jitter`.

    This is photo_0008, measured: the breadth flattens at 537-547 for ten samples and never
    recovers, because a tube top has no waist. The point is that "the minimum" is then a
    matter of noise, which is what makes an argmin the wrong thing to read.

    `jitter` is kept under PLATEAU_TOL so the whole band counts as one plateau - that is what
    "flat" has to mean for the reading to be wrong in the first place.
    """
    assert jitter < PLATEAU_TOL, "a flat torso must be flatter than the tolerance that groups it"
    top = np.array(centre, float)
    size = int(span * 2.6)
    yy, xx = np.mgrid[0:size, 0:size].astype(float)
    f = (yy - top[1]) / span
    wobble = 1.0 + jitter * np.sin(f * 37.0)          # deterministic, no rng needed
    half = width * wobble / 2.0
    body = (f >= 0.0) & (f <= 1.0) & (np.abs(xx - top[0]) <= half)
    pose = {"points": np.zeros((33, 2), float), "visibility": np.ones(33),
            "in_frame": np.ones(33, bool)}
    for idx, sign in ((11, 1), (12, -1)):
        pose["points"][idx] = top + np.array([1.0, 0.0]) * (sign * width / 2)
    for idx, sign in ((23, 1), (24, -1)):
        pose["points"][idx] = top + np.array([0.0, 1.0]) * span + np.array([1.0, 0.0]) * (sign * width / 2)
    return body, pose


def test_plateau_not_argmin() -> None:
    print("\na flat torso: the minimum is a plateau, so read its middle and admit the doubt")
    body, pose = flat_torso_body()
    m = measure(body, pose, target="body")
    expect("the tube measures", m.get("usable") is not False, str(m.get("note", "")))
    expect("its waist plateau is wide in position",
           m.get("waist_plateau_frac", 0) >= HALF_BAND * 1.5,
           f"plateau spans {m.get('waist_plateau_frac')} of the span over {m.get('waist_plateau')} samples")
    expect("and carries a real spread, unlike a clean dip", m.get("waist_spread", 0) > 0.004,
           f"waist_spread={m.get('waist_spread')}")
    expect("an uncertainty interval came out wider than the ratio",
           m["waist_over_hip_range"][1] > m["waist_over_hip_range"][0],
           str(m.get("waist_over_hip_range")))

    # A clean dip on the same body shape must be far more certain than a flat one.
    clean = {"shoulder": 375.0, "waist": 300.0, "hip": 375.0}
    sharp, sharp_pose = synthetic_body(**clean)
    ms = measure(sharp, sharp_pose, target="body")
    expect("a real waist plateau has almost no spread", ms["waist_spread"] < 0.005,
           f"waist_spread={ms['waist_spread']}")
    expect("so its interval is tight",
           ms["waist_over_hip_range"][1] - ms["waist_over_hip_range"][0] < 0.02,
           str(ms["waist_over_hip_range"]))
    expect("and it still classifies", body_shape(ms)["shape"] == "hourglass",
           body_shape(ms)["rule"])


def test_indeterminate_at_a_boundary() -> None:
    print("\na boundary inside the error bar is reported, not guessed")
    base = {"shoulder": 400.0, "waist": 336.0, "hip": 400.0, "usable": True, "violations": []}
    got = body_shape(base)
    expect("a number away from a boundary still names a shape", got["shape"] != "indeterminate",
           f"{got['shape']}: {got['rule']}")

    # waist/hip 0.84, but the measurement only resolves 0.82-0.87, and 0.85 is exactly the
    # cut between "has a defined waist" and "does not".
    edge = {**base, "waist_over_hip_range": [0.82, 0.87]}
    got = body_shape(edge)
    expect("straddling the waist boundary gives indeterminate", got["shape"] == "indeterminate",
           f"{got['shape']}: {got['rule']}")
    expect("and the reason names the interval and the boundary",
           "0.82" in got["rule"] and "0.87" in got["rule"] and "0.85" in got["rule"], got["rule"])
    expect("and says which question it could not answer", "waist" in got["rule"], got["rule"])

    touch = {**base, "waist_over_hip_range": [0.83, 0.85]}
    expect("an interval that merely TOUCHES a boundary is still ambiguous, because the rule is strict",
           body_shape(touch)["shape"] == "indeterminate",
           "wh > 0.85 takes the no-waist branch, so a true value of exactly 0.85 and one of 0.84 "
           "land in different shapes and the measurement cannot tell them apart")

    sh = {"shoulder": 420.0, "waist": 280.0, "hip": 400.0, "usable": True, "violations": [],
          "shoulder_over_hip_range": [1.02, 1.09]}
    expect("the same applies to whether shoulders and hips are even",
           body_shape(sh)["shape"] == "indeterminate", body_shape(sh)["rule"])
    expect("and it says so in those words", "shoulders and hips are even" in body_shape(sh)["rule"],
           body_shape(sh)["rule"])


def test_ratio_range() -> None:
    print("\nratio_range is pessimistic in the right direction")
    lo, hi = ratio_range(100.0, 0.10, 50.0, 0.10)
    expect("both ends widen outward", lo < 2.0 < hi, f"[{lo:.3f}, {hi:.3f}]")
    expect("and it brackets the point estimate", lo <= 2.0 <= hi, f"[{lo:.3f}, {hi:.3f}]")
    zl, zh = ratio_range(100.0, 0.0, 50.0, 0.0)
    expect("no spread gives no interval", abs(zl - 2.0) < 1e-9 and abs(zh - 2.0) < 1e-9,
           f"[{zl}, {zh}]")
    expect("a denominator that could reach zero does not divide by zero",
           ratio_range(100.0, 0.0, 50.0, 2.0)[0] == 0.0, str(ratio_range(100.0, 0.0, 50.0, 2.0)))


def test_roundtrip() -> None:
    print("\nsynthetic body, upright, no gap")
    want = {"shoulder": 375.0, "waist": 300.0, "hip": 375.0}
    body, pose = synthetic_body(**want)
    m = measure(body, pose, target="body")
    for k, v in want.items():
        check(k, m[k], v)
    expect("no anatomy violations", not m["violations"], "; ".join(m["violations"]))
    expect("reported as hourglass",
           body_shape(m)["shape"] == "hourglass", body_shape(m)["rule"])


def test_leaning() -> None:
    print("\nsynthetic body leaning 30 degrees - widths must not change")
    want = {"shoulder": 375.0, "waist": 300.0, "hip": 375.0}
    upright, p0 = synthetic_body(**want)
    leaning, p1 = synthetic_body(**want, tilt_deg=30.0, centre=(600.0, 150.0))
    for k, v in want.items():
        check(f"leaning {k}", measure(leaning, p1)[k], measure(upright, p0)[k], tol=0.03)


def test_leg_gap() -> None:
    print("\nsynthetic body with a 60px gap between the legs at the hip")
    body, pose = synthetic_body(375.0, 300.0, 375.0, leg_gap=60.0)
    m = measure(body, pose)
    check("hip span across the gap", m["hip"], 375.0)
    expect("gap is visible, not absorbed", m["hip_groups"] > 1, f"hip_groups={m['hip_groups']}")
    expect("ink is short of the span", m["hip_ink"] < m["hip"] - 30,
           f"ink={m['hip_ink']} span={m['hip']}")


def test_mirror() -> None:
    print("\nmirrored selfie - laterality repaired before measuring")
    body, pose = synthetic_body(375.0, 300.0, 375.0)
    width = int(pose["points"][:, 0].max() - pose["points"][:, 0].min()) + 200
    body = np.pad(body, ((0, 0), (0, width)), constant_values=False)
    mirrored = {"points": pose["points"].copy(), "visibility": np.ones(33), "in_frame": np.ones(33, bool)}
    mirrored["points"][:, 0] = width - pose["points"][:, 0]        # flip horizontally

    expect("upright read as not mirrored", not is_mirrored(pose),
           f"tilt={shoulder_tilt_deg(pose):.1f}")
    expect("selfie read as mirrored", is_mirrored(mirrored),
           f"tilt={shoulder_tilt_deg(mirrored):.1f}")
    fixed, flipped = unmirror(mirrored)
    expect("repair applied", flipped)
    expect("tilt back near upright", abs(shoulder_tilt_deg(fixed)) < 20,
           f"tilt={shoulder_tilt_deg(fixed):.1f}")
    check("hip unchanged by the repair", measure(body, fixed)["hip"], 375.0, tol=0.05)


def test_foreshortening() -> None:
    print("\nsynthetic body turned side-on - shape ratios must hold, cm must not")
    body, pose = synthetic_body(375.0, 300.0, 375.0)
    turned = {k: (v.copy() if isinstance(v, np.ndarray) else v) for k, v in pose.items()}
    mid = float(pose["points"][[11, 12], 0].mean())   # squeeze the shoulder span: cos(yaw)
    for idx in (11, 12):
        turned["points"][idx, 0] = mid + 0.25 * (pose["points"][idx, 0] - mid)
    upright, side = measure(body, pose), measure(body, turned)
    check("waist/hip survives the turn", side["waist_over_hip"], upright["waist_over_hip"], tol=0.06)
    expect("turn is reported", side["foreshorten"] < upright["foreshorten"],
           f"{side['foreshorten']} < {upright['foreshorten']}")


def test_anchors() -> None:
    print("\nanchors are where the anatomy is, not the widest row nearby")
    body, pose = synthetic_body(375.0, 300.0, 375.0)
    m = measure(body, pose)
    expect(f"waist near {WAIST_FRAC} of the span", abs(m["waist_frac"] - WAIST_FRAC) <= 0.07,
           f"waist_frac={m['waist_frac']}")
    expect(f"hip near {HIP_FRAC} of the span", abs(m["hip_frac"] - HIP_FRAC) <= 0.07,
           f"hip_frac={m['hip_frac']}")

    skirt, p2 = synthetic_body(375.0, 300.0, 375.0)
    skirt[420:, :] = False                # a long straight skirt below the hip
    skirt[420:, 200:600] = True
    m2 = measure(skirt, p2)
    check("skirt does not become the hip", m2["hip"], 375.0, tol=0.08)


def test_axis_band() -> None:
    print("\naxis_band: same rectangle upright, follows the body when leaning")
    from body_metrics import axis_band  # noqa: PLC0415

    want = {"shoulder": 375.0, "waist": 300.0, "hip": 375.0}
    body, pose = synthetic_body(**want)
    frame = axis_frame(pose)
    centre, half = 400.0, 120.0

    band = axis_band(frame, 0.60, 0.76, body.shape, center_x=centre, half_width=half)
    rows = np.flatnonzero(band.any(1))
    expect("upright band sits at 0.60-0.76 of the span",
           abs(rows.min() - (200 + 0.60 * 500)) <= 3 and abs(rows.max() - (200 + 0.76 * 500)) <= 3,
           f"rows {rows.min()}-{rows.max()}")
    expect("upright band spans the requested width",
           abs((band.any(0).sum()) - 2 * half) <= 3, f"{band.any(0).sum()} columns")

    # A leaning body: centred on the axis (center_x=None) the slab must stay on the body.
    # A column picked for the upright case slides it sideways, which is the documented trap.
    leaning, pose2 = synthetic_body(**want, tilt_deg=35.0, centre=(600.0, 150.0))
    axis = axis_band(axis_frame(pose2), 0.60, 0.76, leaning.shape, half_width=half)
    expect("leaning band on the axis stays on the body", (axis & leaning).sum() / axis.sum() > 0.95,
           f"{(axis & leaning).sum() / axis.sum():.0%} of the slab is body")
    naive = axis_band(axis_frame(pose2), 0.60, 0.76, leaning.shape, center_x=600.0,
                      half_width=half)
    expect("the upright column is the wrong column when leaning",
           (naive & leaning).sum() / naive.sum() < 0.9,
           f"{(naive & leaning).sum() / naive.sum():.0%} of the slab is body")
    rows2 = np.flatnonzero(axis.any(1))
    expect("leaning band is diagonal, not a stripe",
           rows2.max() - rows2.min() > 0.25 * 500,
           f"rows {rows2.min()}-{rows2.max()} vs span 500")


def test_targets() -> None:
    print("\nthe two targets cannot be confused")
    # A person in a wide skirt: a real outfit, an impossible body.
    skirt, pose = synthetic_body(375.0, 300.0, 400.0)
    skirt[500:, 150:660] = True
    as_fit = measure(skirt, pose, target="fit")
    as_body = measure(skirt, pose, target="body")

    expect("fit accepts the skirt", as_fit["usable"], "; ".join(as_fit["violations"]))
    expect("body rejects the skirt", not as_body["usable"],
           "the gate did not fire - body and fit are interchangeable")
    expect("body says why", any("for a body" in v for v in as_body["violations"]),
           "; ".join(as_body["violations"]) or "no violation named the target")
    expect("fit records its target", as_fit.get("target") == "fit")

    try:
        measure(skirt, pose, target="torso")
        expect("unknown target is refused", False, "no error raised")
    except ValueError:
        expect("unknown target is refused", True)


# ---------------------------------------------------------------- Sapiens body mask

def sapiens_scene(shoulder: float = 375.0, waist: float = 300.0, hip: float = 375.0,
                  span: float = 500.0, centre: tuple[float, float] = (400.0, 200.0),
                  trunk_shoulder: float = 250.0, forearm: float = 40.0) -> tuple[np.ndarray, dict]:
    """A synthetic Sapiens probability stack, so the mask rules can be tested with no GPU.

    Same frame as `synthetic_body()`, so every width is known exactly, but built out of Sapiens'
    28 classes and carrying the things that break a clothes parser:

      * `Hair` hanging over the shoulders, *wider* than the shoulders,
      * `Left/Right_Upper_Arm` outboard of the trunk, which is what makes the shoulder breadth,
      * `Left/Right_Lower_Arm` hanging beside the trunk, one of them across the waist,
      * `Left_Hand` at the end of the near arm.

    The trunk alone is `trunk_shoulder` wide at the shoulder line; only the upper arms reach
    `shoulder`. That is the photo_0008 situation - delete the hair and the arms, as
    `silhouette_mask()` does, and the shoulder line is left with the top of a swimsuit.
    """
    ids = _sapiens_ids()
    top = np.array(centre, float)
    size = int(span * 2.6)
    f, lat = _sapiens_frame(size, top, span)

    lab = np.zeros((size, size), np.uint8)                       # 0 = Background
    profile = width_profile(f, trunk_shoulder, waist, hip)
    half = profile / 2
    lab[(f >= 0.0) & (f <= 1.0) & (np.abs(lat) <= half)] = ids["Torso"]

    left = lat > 0                                       # landmark 11 is the subject's left
    arms = ((f > -0.02) & (f < 0.38) & (np.abs(lat) > half) & (np.abs(lat) <= shoulder / 2))
    lab[arms & left] = ids["Left_Upper_Arm"]
    lab[arms & ~left] = ids["Right_Upper_Arm"]
    hang = (f > 0.38) & (f < 1.02) & (np.abs(lat) > half) & (np.abs(lat) <= half + forearm)
    lab[hang] = ids["Left_Lower_Arm"]
    lab[(f >= 1.02) & (f < 1.14) & (np.abs(lat) > half) & (np.abs(lat) <= half + forearm)] = \
        ids["Left_Hand"]
    # a forearm lying ACROSS the waist, in the middle of the trunk: two runs where it passes.
    # This one overwrites the trunk, which is the point - it is in front of the body.
    lab[(f > 0.665) & (f < 0.695) & (np.abs(lat) < 110)] = ids["Right_Lower_Arm"]
    # hair, wider than the shoulders and reaching down over them
    lab[(f > -0.30) & (f < 0.02) & (np.abs(lat) > shoulder / 2)
        & (np.abs(lat) <= shoulder / 2 + 90)] = ids["Hair"]

    probs = np.zeros((len(ids), size, size), np.float16)
    probs[lab, np.arange(size)[:, None], np.arange(size)[None, :]] = 1.0
    return probs, _sapiens_pose(shoulder, hip, span, top)


def _sapiens_ids() -> dict[str, int]:
    import body_mask_sapiens  # noqa: PLC0415

    return body_mask_sapiens.part_ids()


def _sapiens_frame(size: int, top: np.ndarray, span: float) -> tuple[np.ndarray, np.ndarray]:
    """(frac along the body axis, sideways offset) for every pixel - upright, facing camera."""
    yy, xx = np.mgrid[0:size, 0:size].astype(float)
    return ((yy - top[1]) / span, xx - top[0])


def _sapiens_pose(shoulder: float, hip: float, span: float, top: np.ndarray) -> dict:
    """A pose matching `sapiens_scene()`: landmark 11 on +x, so the shoulder line reads ~0 deg."""
    pose = {"points": np.zeros((33, 2), float), "visibility": np.ones(33),
            "in_frame": np.ones(33, bool)}
    for idx, sign in ((11, 1), (12, -1)):
        pose["points"][idx] = top + np.array([sign * shoulder / 2, 0.0])
    for idx, sign in ((23, 1), (24, -1)):
        pose["points"][idx] = top + np.array([sign * hip / 2, float(span)])
    return pose


def _waist_groups(mask: np.ndarray, pose: dict) -> int:
    """How many separate runs the waist line crosses - what a limb in front splits."""
    frame = axis_frame(pose)
    origin = frame["shoulder_mid"] - frame["up"] * (WAIST_FRAC * frame["span"])
    b = breadth(mask, origin, frame["across"], frame["span"] * 1.2)
    return 0 if b is None else b["groups"]


def test_body_mask_policy() -> None:
    """The four rules in `body_mask_sapiens`, checked without the 4.5 GB checkpoint."""
    print("\nSapiens body mask: which parts it keeps, on a synthetic 28-class stack")
    import body_mask_sapiens  # noqa: PLC0415

    ids = _sapiens_ids()
    probs, pose = sapiens_scene()
    lab = probs.argmax(0)

    # The policy is which classes survive; a morphological close afterwards can grow the mask
    # back over a thin limb, so the class test reads the UNCLOSED mask.
    raw = body_mask_sapiens.body_mask(probs, pose, close_frac=0.0)
    closed = body_mask_sapiens.body_mask(probs, pose)

    expect("hair is not body", not raw[lab == ids["Hair"]].any(),
           f"{int(raw[lab == ids['Hair']].sum())} px of hair kept")
    expect("hands are not body", not raw[lab == ids["Left_Hand"]].any())
    expect("forearms are not body",
           not raw[lab == ids["Left_Lower_Arm"]].any() and
           not raw[lab == ids["Right_Lower_Arm"]].any(),
           f"{int(raw[lab == ids['Left_Lower_Arm']].sum())} px of forearm kept")
    expect("the upper arms ARE the shoulder",
           raw[lab == ids["Left_Upper_Arm"]].any() and raw[lab == ids["Right_Upper_Arm"]].any())
    expect("the trunk is body", raw[lab == ids["Torso"]].sum() > 0.05 * raw.size)
    expect("background is not body", not raw[lab == 0].any())
    expect("mask is at the pose's resolution", raw.shape == probs.shape[1:])

    bod = measure(raw, pose, target="body")
    check("shoulder", bod["shoulder"], 375.0, tol=0.03)
    check("waist", bod["waist"], 300.0, tol=0.05)
    check("hip", bod["hip"], 375.0, tol=0.03)
    expect("no violations", not bod["violations"], "; ".join(bod["violations"]))

    # A forearm lying across the waist splits the line into two runs. `plausibility()` counts
    # runs, so without the closing this is a structural violation of the body's own mask.
    # (The widths above are read UNCLOSED on purpose: a close of 0.10 of the span also fills
    # the notch a hanging forearm leaves, which is a real effect on the photos and not
    # something this test wants to hide behind a tolerance.)
    print(f"       waist line crosses {_waist_groups(raw, pose)} run(s) unclosed, "
          f"{_waist_groups(closed, pose)} closed")
    expect("a limb in front of the waist splits the line", _waist_groups(raw, pose) > 1)
    expect("closing welds the waist line back together", _waist_groups(closed, pose) == 1)

    # The clothes parser's mask on the same scene: person minus arms, hair and hands.
    clothes = (lab > 0) & ~np.isin(lab, [ids[n] for n in
                                         ("Hair", "Left_Hand", "Left_Lower_Arm", "Right_Lower_Arm",
                                          "Left_Upper_Arm", "Right_Upper_Arm")])
    as_body = measure(clothes, pose, target="body")
    check("...and its shoulder is only the trunk", as_body["shoulder"], 250.0, tol=0.03)
    expect("the clothes mask cannot answer for a body", not as_body["usable"],
           "; ".join(as_body["violations"]) or "usable - the targets are interchangeable")
    expect("and it says why", any("for a body" in v for v in as_body["violations"]),
           "; ".join(as_body["violations"]) or "no violation named the target")


def test_closing_fills_a_notch() -> None:
    """The photo_0033 shape: the mask narrows by half in one step, which no waist does.

    Unclosed, `_at(pick="min")` finds the narrow strip under the hem and calls it the waist.
    Closed, the notch is filled and the waist is the trunk's.
    """
    print("\nclosing: a notch in the outline is not a waist")
    import body_mask_sapiens  # noqa: PLC0415

    ids = _sapiens_ids()
    span, top = 500.0, np.array([400.0, 200.0])
    size = int(span * 2.6)
    f, lat = _sapiens_frame(size, top, span)
    lab = np.zeros((size, size), np.uint8)
    # the trunk, then a gathered waistband that is 80 px narrower across than the waist above
    # and below it - the photo_0033 outline, where the mask steps in and `_at` calls it a waist
    profile = np.where((f >= 0.655) & (f <= 0.705), 220.0,
                       width_profile(f, 375.0, 300.0, 375.0))
    lab[(f >= 0.0) & (f <= 1.0) & (np.abs(lat) <= profile / 2)] = ids["Torso"]
    probs = np.zeros((len(ids), size, size), np.float16)
    probs[lab, np.arange(size)[:, None], np.arange(size)[None, :]] = 1.0
    pose = _sapiens_pose(375.0, 375.0, span, top)

    unclosed = measure(body_mask_sapiens.body_mask(probs, pose, close_frac=0.0),
                       pose, target="body")
    closed = measure(body_mask_sapiens.body_mask(probs, pose), pose, target="body")
    print(f"       waist unclosed={unclosed.get('waist')}  closed={closed.get('waist')}"
          f"  (trunk is 300)")
    expect("unclosed, the notch is read as the waist", abs(unclosed.get("waist", 0) - 220) <= 4,
           f"waist={unclosed.get('waist')} (the waistband is 220, the trunk is 300)")
    check("closed, the notch is filled", closed["waist"], 300.0, tol=0.05)
    expect("and the closed measurement is usable", closed["usable"],
           "; ".join(closed["violations"]))
    expect("the unclosed one is not - that is what the closing is for",
           not unclosed["usable"], "; ".join(unclosed.get("violations", [])))


def test_sapiens_licence() -> None:
    """The licence has to reach the caller, not sit in a docstring."""
    print("\nSapiens licence")
    import body_mask_sapiens  # noqa: PLC0415

    expect("flagged non-commercial", body_mask_sapiens.NON_COMMERCIAL is True)
    expect("named CC-BY-NC-4.0", "CC-BY-NC-4.0" in body_mask_sapiens.LICENCE)
    notice = body_licence()
    expect("body_licence() names the model and the restriction",
           "Sapiens" in notice and "NON-COMMERCIAL" in notice, notice)

    probs, pose = sapiens_scene()
    m = measure_body(probs, pose)
    expect("every result carries the licence", m.get("licence") == "CC-BY-NC-4.0, non-commercial",
           str(m.get("licence")))
    expect("every result says where the mask came from",
           "Sapiens" in str(m.get("mask_source")), str(m.get("mask_source")))
    expect("measure_body() matches measure() on the same mask",
           abs(m["shoulder"] - measure(body_mask_sapiens.body_mask(probs, pose), pose,
                                       target="body")["shoulder"]) < 0.05)


def test_sapiens_real_photo(analysis: Path, jpegs: Path) -> None:
    """The whole point, on a real photograph: a body mask measures a body, the outfit does not."""
    print("\na real photo: Sapiens body mask vs the clothes parser's silhouette")
    import body_mask_sapiens  # noqa: PLC0415

    report = analysis / "photo_0037" / "report.json"
    jpeg = jpegs / "photo_0037.jpg"
    if not report.exists():
        return skip("real photo", f"no analysis at {report} - run analyze_person first")
    if not jpeg.exists():
        return skip("real photo", f"no source photo at {jpeg} - pass --photos")
    if not body_mask_sapiens.SAPIENS_MODEL.exists():
        return skip("real photo", f"no Sapiens checkpoint at {body_mask_sapiens.SAPIENS_MODEL}")

    report_json = json.loads(report.read_text(encoding="utf-8"))
    pose = pose_from_report(report_json)
    labels = np.asarray(Image.open(report.parent / "labels.png"))
    hands_path = report.parent / "masks" / "hands.png"
    hands = np.asarray(Image.open(hands_path)) > 127 if hands_path.exists() else None
    clothes = silhouette_mask(labels, hands)

    mask = body_mask_sapiens.body_mask(Image.open(jpeg).convert("RGB"), pose)
    expect("the mask is at the photo's resolution", mask.shape == labels.shape,
           f"{mask.shape} vs {labels.shape}")
    body = measure(mask, pose, target="body")
    outfit = measure(clothes, pose, target="body")

    print(f"       body   s={body.get('shoulder'):.0f} w={body.get('waist'):.0f} "
          f"h={body.get('hip'):.0f}  waist/hip={body.get('waist_over_hip'):.2f} "
          f"hip/shoulder={body.get('hip_over_shoulder'):.2f}")
    print(f"       outfit s={outfit.get('shoulder'):.0f} w={outfit.get('waist'):.0f} "
          f"h={outfit.get('hip'):.0f}  waist/hip={outfit.get('waist_over_hip'):.2f} "
          f"hip/shoulder={outfit.get('hip_over_shoulder'):.2f}")
    expect("Sapiens body mask IS usable as a body", body["usable"],
           "; ".join(body["violations"]))
    expect("the clothes silhouette is NOT", not outfit["usable"],
           "; ".join(outfit["violations"]) or "usable - the two targets are interchangeable")
    expect("the difference is not noise",
           abs(body["hip_over_shoulder"] - outfit["hip_over_shoulder"]) > 0.1,
           f"{body['hip_over_shoulder']} vs {outfit['hip_over_shoulder']}")
    expect("a shape follows from it", body_shape(body)["shape"] != "undefined",
           body_shape(body)["rule"])
    body_mask_sapiens.release()


def test_refuses() -> None:
    print("\nrefuses to answer rather than answering wrongly")
    _, pose = synthetic_body(375.0, 300.0, 375.0)
    empty = np.zeros_like(np.pad(np.zeros((10, 10), bool), ((0, 0), (0, 0))))
    m = measure(np.zeros((900, 900), bool), pose)
    expect("empty mask is not usable", not m.get("usable", False), str(m.get("note")))
    expect("empty mask gives no shape", body_shape(m)["shape"] == "undefined")

    m2 = measure(*synthetic_body(375.0, 300.0, 375.0))
    m2["usable"], m2["violations"] = False, ["waist_over_hip=0.20 outside 0.6-1.1"]
    expect("a violated measurement blocks the shape", body_shape(m2)["shape"] == "undefined")


# ---------------------------------------------------------------- real photos

def line_labels(labels: np.ndarray, frame: dict, frac: float) -> str:
    """Which labels the sampling line at `frac` of the span actually crosses.

    The measurements only mean something if the mask holds the body. This reads the
    same line off the raw label map, so a width that is too wide can be traced to the
    thing that made it wide instead of guessed at.
    """
    from body_metrics import HIP_FRAC, WAIST_FRAC  # noqa: PLC0415

    span = frame["span"]
    across, up = frame["across"], frame["up"]
    origin = frame["shoulder_mid"] - up * (frac * span)
    ts = np.linspace(-span * 1.2, span * 1.2, 512)
    xi = np.rint(origin[0] + ts * across[0]).astype(int)
    yi = np.rint(origin[1] + ts * across[1]).astype(int)
    inside = (xi >= 0) & (xi < labels.shape[1]) & (yi >= 0) & (yi < labels.shape[0])
    vals = labels[yi[inside], xi[inside]]
    vals = vals[vals > 0]
    if len(vals) == 0:
        return "-"
    ids, counts = np.unique(vals, return_counts=True)
    order = np.argsort(-counts)[:3]
    return " ".join(f"{LABELS.get(int(ids[i]), int(ids[i]))}:{counts[i]}"
                    for i in order)


def run_photos(folder: Path, jpegs: Path | None = None, sapiens: bool = False) -> None:
    """Re-measure every saved analysis as both targets, with Sapiens' body mask alongside.

    The `silhouette_mask` is all the clothes parser can give, so the "body" column is
    what happens when a system asks about the person and is handed the outfit. It reads
    `REFUSED` on every clothed photo - that refusal is the guarantee, not a failure.

    With `--sapiens` the `Sapiens` column repeats the body measurement on a mask built from
    Meta Sapiens' 28 body parts instead. It needs the checkpoint and the source photos; both
    are named in the output if they are missing, and the column reads `n/a` rather than
    silently passing.
    """
    sap = None
    if sapiens:
        try:
            import body_mask_sapiens  # noqa: PLC0415

            if not body_mask_sapiens.SAPIENS_MODEL.exists():
                print(f"\n  --sapiens: no checkpoint at {body_mask_sapiens.SAPIENS_MODEL}")
            elif jpegs is None or not jpegs.is_dir():
                print(f"\n  --sapiens: no source photos; pass --photos")
            else:
                sap = body_mask_sapiens
        except Exception as exc:  # noqa: BLE001 - a missing torch must not kill the report
            print(f"\n  --sapiens unavailable: {exc}")

    head = (f"\n{'photo':<12}{'shldr':>6}{'waist':>6}{'hip':>6}{'w/h':>6}{'h/s':>6}{'foresh':>7}"
            f"{'mir':>4}  {'fit form':<18}{'body':<10}")
    head += f"{'Sapiens':<34}" if sap else ""
    print(head)
    print("-" * (len(head) - 44 if sap else 122))
    reports = sorted(folder.glob("*/report.json"))
    ok_fit = ok_body = ok_sap = 0
    for report_path in reports:
        report = json.loads(report_path.read_text(encoding="utf-8"))
        pose = pose_from_report(report)
        labels = np.asarray(Image.open(report_path.parent / "labels.png"))
        hands_path = report_path.parent / "masks" / "hands.png"
        hands = np.asarray(Image.open(hands_path)) > 127 if hands_path.exists() else None
        mask = silhouette_mask(labels, hands)

        fit = measure(mask, pose, target="fit")
        bod = measure(mask, pose, target="body")
        if "shoulder" not in fit:
            print(f"{report_path.parent.name:<12}{fit.get('note', 'no metrics')}")
            continue
        ok_fit += fit["usable"]
        ok_body += bod["usable"]
        frame = axis_frame(unmirror(pose)[0])
        seen = (line_labels(labels, frame, WAIST_FRAC) + " | " + line_labels(labels, frame, HIP_FRAC))
        fit_word = body_shape({**fit, "violations": []})["shape"] if fit["usable"] else "refused"
        body_word = "REFUSED" if not bod["usable"] else "ok"
        line = (f"{report_path.parent.name:<12}{fit['shoulder']:>6.0f}{fit['waist']:>6.0f}"
                f"{fit['hip']:>6.0f}{fit['waist_over_hip']:>6.2f}{fit['hip_over_shoulder']:>6.2f}"
                f"{fit['foreshorten']:>7.2f}{str(fit['repaired_mirror'])[0]:>4}  "
                f"{fit_word:<18}{body_word:<10}")
        if sap is not None:
            jpeg = jpegs / f"{report_path.parent.name}.jpg"
            if jpeg.exists():
                s = measure_body(Image.open(jpeg).convert("RGB"), pose)
                ok_sap += s.get("usable", False)
                cell = (f"{s['shoulder']:.0f}/{s['waist']:.0f}/{s['hip']:.0f} "
                        f"h/s={s['hip_over_shoulder']:.2f} ") if "shoulder" in s else "no metrics "
                line += f"{'OK ' if s.get('usable') else 'REFUSED '}{cell:<27}"
            else:
                line += f"{'n/a - no source jpeg':<34}"
        print(line + " " + seen)
        for bad in fit["violations"]:
            print(f"{'':<12}  ! fit: {bad}")
        for bad in bod["violations"][:2]:
            print(f"{'':<12}  x body: {bad}")
        if sap is not None:
            print(f"{'':<12}  ({sap.LICENCE})")
    print(f"\n  usable as a fit form:  {ok_fit}/{len(reports)}")
    print(f"  usable as a body, clothes parser's mask:  {ok_body}/{len(reports)}"
          f"   <- it labels a skirt as a skirt, so this is expected to be low")
    if sap is not None:
        print(f"  usable as a body, Sapiens body mask:     {ok_sap}/{len(reports)}"
              f"   <- Meta Sapiens is CC-BY-NC-4.0, non-commercial")
    if sap is not None:
        sap.release()


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--analysis", default=str(ROOT / "outputs" / "train_analysis"),
                    help="folder of analyze_person output directories")
    ap.add_argument("--photos", default=str(TRAIN_JPEGS),
                    help="folder of source JPEGs; needed to run Sapiens on a photo")
    ap.add_argument("--sapiens", action="store_true",
                    help="also measure every photo with the Sapiens body mask (needs the "
                         "checkpoint and --photos; about 3 s of GPU per photo)")
    ap.add_argument("--no-sapiens", action="store_true",
                    help="skip the real-photo Sapiens check as well as the table column")
    args = ap.parse_args()

    for fn in (test_roundtrip, test_leaning, test_leg_gap, test_mirror,
               test_foreshortening, test_anchors, test_axis_band, test_ratio_range,
               test_plateau_not_argmin, test_indeterminate_at_a_boundary, test_targets,
               test_body_mask_policy, test_closing_fills_a_notch, test_sapiens_licence,
               test_refuses):
        fn()

    folder = Path(args.analysis)
    jpegs = Path(args.photos)
    if not args.no_sapiens:
        test_sapiens_real_photo(folder, jpegs)
    if folder.is_dir():
        run_photos(folder, jpegs, sapiens=args.sapiens)
    else:
        print(f"\nno analysis folder at {folder}")

    print()
    if SKIPS:
        print(f"{len(SKIPS)} check(s) skipped: " + ", ".join(SKIPS))
    if FAILS:
        print(f"FAILED {len(FAILS)}: " + ", ".join(FAILS))
        return 1
    print("all checks passed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
