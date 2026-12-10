"""Body measurements that survive the camera angle.

Why this module exists
----------------------
`analyze_person.proportions()` reports every width as a ratio to the
*shoulder-joint width* - the distance between pose landmarks 11 and 12. Measured on
the 12 photos in `outputs/train_analysis`, that denominator is not a usable scale:

    photo      shoulder_joint/torso_length     hip_joint/shoulder_joint
    photo_0077            0.172                        0.564
    photo_0008            0.225                        0.108
    photo_0041            0.297                        0.766
    photo_0033            0.352                        0.616
    photo_0021            0.362                        0.497
    photo_0009            0.368                        0.791
    photo_0037            0.480                        0.633
    photo_0099            0.542                        0.570
    photo_0026            0.612                        0.549
    photo_0104            0.673                        0.517
    photo_0015            0.699                        0.519
    photo_0010            0.860                        0.513

Shoulder-joint span over the shoulder-to-hip *vertical* distance sits near 0.75 for
an upright adult. It cannot vary 5x between two people standing up, and it does,
because the horizontal distance between the two shoulder landmarks collapses
towards zero as the body turns - in a profile the near shoulder lands on top of the
far one. Every `*_ratio` in the report inherits that factor, so it measures camera
angle as much as it measures the person.

Three rules replace it.

**1. Compare breadth to breadth.** Horizontal extents of roughly parallel body
segments are all scaled by cos(yaw), so `shoulder/hip` and `waist/hip` survive the
body turning. A *vertical* length is not scaled that way, so no width-over-length
ratio is used to decide shape here. Foreshortening is still reported, as
`foreshorten`, and it is what gates the centimetre conversion - not the shape.

**2. Anchor widths to landmarks, in a narrow band.** The waist is read at 0.68 of
the shoulder-to-hip span and the hip at 0.95, each searched within +/-0.07 of
that. `proportions()` searched 0.35-0.85 for the waist and +/-0.25 around the hip
joints - bands half the torso long, which find a skirt hem rather than a hip.
Measured on the same 12 photos, its waist/hip ranges 0.177 to 0.778 where adult
waist/hip *circumference* is 0.70-1.05. The 0.68 anchor is not a guess: it is where
the bare midriff actually sits in `photo_0026`, measured at 0.63-0.72 of the span
(see docs/BODY_COVERAGE_FINDINGS.md).

**3. A breadth is the whole silhouette, not one run.** `row_width()` returned the
single contiguous run nearest the centre column, so a gap between the legs halved
the hip. Every run along the sampling line is counted here and the outer extent is
reported, with the ink and the group count kept alongside so a leg gap stays
visible instead of silently changing the number.

Mirrored photos are repaired before anything is measured. 5 of the 12 report a
`shoulder_tilt_deg` within 2 degrees of +/-180 (0008, 0021, 0033, 0041, 0077),
which is MediaPipe's left/right laterality running backwards on a selfie. Those are
exactly the five photos in the bottom half of the table above.

`plausibility()` is the "are these details right" gate: it checks the measurements
against adult anatomy and returns the violations rather than a pass/fail, so a
caller can decide whether to use them. Nothing here silently returns a number it
cannot stand behind.

Where a body mask comes from
----------------------------
`silhouette_mask()` cannot serve target "body", and the gate above is what proved it: on the
12 photos in `outputs/train_analysis` the gate fired on all 12, because that mask is built out
of a *clothes* parser. Delete the hair and photo_0008's shoulder line is left with a 274 px
swimsuit strap; count the forearms and photo_0008's waist reads 1811 px against a 717 px
shoulder. `body_mask_sapiens.py` builds the mask from Meta Sapiens' 28 body parts instead,
which can tell an upper arm from a forearm and a head from a trunk, and
`measure_body()` below runs the whole thing. With it, target "body" is usable on 6 of the 12
- the other six refuse, which for a person in a dress is the correct answer.

Sapiens is CC-BY-NC-4.0, non-commercial; every result from `measure_body()` carries `licence`.
"""

from __future__ import annotations

import numpy as np

# Pairs that swap together when the pose's laterality is reversed.
MIRROR_PAIRS = ((11, 12), (13, 14), (15, 16), (23, 24), (25, 26), (27, 28))
SHOULDERS = (11, 12)
HIPS = (23, 24)

# Where the waist and hip sit along the shoulder-mid -> hip-mid span. See the module
# docstring: 0.68 is measured off photo_0026, 0.95 is the trochanter, level with the
# hip joints the pose reports.
WAIST_FRAC, HIP_FRAC, SHOULDER_FRAC = 0.68, 0.95, 0.04
HALF_BAND = 0.07

# Adult anatomy bounds, as breadth-over-breadth, for a target of "body" only.
# Deliberately wide: these reject measurements that are broken, not bodies that are
# unusual. They are NOT applied to a target of "fit" - a skirt legitimately puts the
# hip 1.8x the shoulder, so a bound that catches a broken measurement would also
# reject a real coat. See `plausibility()`.
ANATOMY = {
    "hip_over_shoulder": (0.55, 1.35),
    "waist_over_hip": (0.60, 1.10),
    "waist_over_shoulder": (0.55, 1.15),
    "shoulder_over_hip": (0.74, 1.45),
}
# Below this the body is turned far enough that breadths are heavily foreshortened.
# Shape ratios still hold (rule 1) but centimetres do not.
FORESHORTEN_MIN = 0.45

# How close to the extreme a breadth has to be to count as part of the same plateau, as a
# fraction of the extreme itself. A waist is a flat stretch rather than a spike, and the extremum
# is read as the plateau's centroid - see `_at()`. Kept tight on purpose: a wider window pulls
# the answer up a taper and changes the measurement, which is a different thing from describing
# it. The width of the tied set is reported separately as `spread`, and that - not this number -
# is what `body_shape` abstains on.
PLATEAU_TOL = 0.01

# Two targets, kept deliberately distinct and never merged:
#   "body" - the person. Needs a mask of the body itself, which the clothes parser
#            cannot give: it labels a skirt as a skirt. Asks `plausibility()` to hold
#            the measurement to ANATOMY, so asking for a body and being handed an
#            outfit fails loudly instead of reporting the skirt as the hip.
#            `measure_body()` below supplies such a mask, from Sapiens.
#   "fit"  - the clothed form a garment has to fit. This is what garment fitting wants
#            and what the existing label map can actually deliver. Only the structural
#            checks apply, because a wide hip is the point rather than a fault.
# Mixing the two is how a system ends up confident about a body it never saw.
TARGETS = ("body", "fit")


# Landmark index by name, as analyze_person writes the pose into report.json.
POSE_NAMES = {"nose": 0, "l_shoulder": 11, "r_shoulder": 12, "l_elbow": 13, "r_elbow": 14,
              "l_wrist": 15, "r_wrist": 16, "l_hip": 23, "r_hip": 24, "l_knee": 25,
              "r_knee": 26, "l_ankle": 27, "r_ankle": 28}


def pose_from_report(report: dict) -> dict | None:
    """Rebuild the array-shaped pose that `measure()` wants from a saved report.json.

    analyze_person keeps the pose as three parallel arrays while it runs, but writes
    report.json as a dict of named joints, so a saved analysis could not be re-measured
    without this. Returns None if the report has no pose at all.
    """
    named = report.get("pose")
    if not named:
        return None
    points = np.zeros((33, 2), float)
    visibility = np.zeros(33, float)
    in_frame = np.zeros(33, bool)
    for name, idx in POSE_NAMES.items():
        joint = named.get(name)
        if not joint:
            continue
        points[idx] = joint["xy"]
        visibility[idx] = float(joint.get("visibility", 0.0))
        in_frame[idx] = bool(joint.get("in_frame", True))
    return {"points": points, "visibility": visibility, "in_frame": in_frame}


def _pt(pose: dict, i: int) -> np.ndarray:
    return np.asarray(pose["points"][i], float)


def _seen(pose: dict, i: int) -> bool:
    return bool(pose["visibility"][i] > 0.5 and pose["in_frame"][i])


def shoulder_tilt_deg(pose: dict) -> float:
    """Signed tilt of the shoulder line, in degrees. Near 0 upright, near +/-180 mirrored."""
    a, b = _pt(pose, 11), _pt(pose, 12)
    return float(np.degrees(np.arctan2(a[1] - b[1], a[0] - b[0])))


def is_mirrored(pose: dict) -> bool:
    """True when the pose's left/right laterality runs backwards, i.e. a selfie.

    MediaPipe puts landmark 11 on the subject's left shoulder, which is the right of
    the image for someone facing the camera. Reverse the image and 11 lands on the
    left of the image, so the shoulder line's angle passes through 180 rather than 0.
    """
    return abs(abs(shoulder_tilt_deg(pose)) - 180.0) < 20.0


def unmirror(pose: dict) -> tuple[dict, bool]:
    """Return the pose with laterality corrected, and whether a swap was applied.

    Points, visibility and in_frame are swapped in pairs so every derived array
    stays index-aligned with the landmark indices.
    """
    if not is_mirrored(pose):
        return pose, False
    out = dict(pose)
    for key in ("points", "visibility", "in_frame"):
        seq = list(pose[key])
        for a, b in MIRROR_PAIRS:
            seq[a], seq[b] = seq[b], seq[a]
        out[key] = seq
    return out, True


def axis_frame(pose: dict) -> dict | None:
    """The body's own vertical axis, so widths are measured across it and not across image rows.

    Returns the shoulder and hip midpoints, the unit vector pointing head-ward along
    the body, the unit vector across it, and the shoulder-to-hip distance in pixels.
    The last one is the only vertical measurement used, and only as a pixel scale.
    """
    if not all(_seen(pose, i) for i in (*SHOULDERS, *HIPS)):
        return None
    sh = np.array([(_pt(pose, 11)[0] + _pt(pose, 12)[0]) / 2,
                   (_pt(pose, 11)[1] + _pt(pose, 12)[1]) / 2])
    hip = np.array([(_pt(pose, 23)[0] + _pt(pose, 24)[0]) / 2,
                    (_pt(pose, 23)[1] + _pt(pose, 24)[1]) / 2])
    up = sh - hip
    span = float(np.hypot(*up))
    if span < 20:                      # too small to aim a line with; a collapsed pose
        return None
    up /= span
    return {"shoulder_mid": sh, "hip_mid": hip, "up": up,
            "across": np.array([-up[1], up[0]]), "span": span}


def _drop_specks(hit: np.ndarray, ts: np.ndarray, min_frac: float) -> np.ndarray:
    """Drop the narrow runs along the line, keeping every run of real body.

    The line is deliberately longer than the body, so a chair, a hand or a second
    person can sit at one end of it, and a gap between the legs splits the body into
    two runs that are both legitimately wide. So runs are judged against the widest
    one rather than against the ends: anything under `min_frac` of it is noise. At 0.12
    a leg is safe (a gap splits the hip into runs of ~40% each) while a hand or a
    strap at the end of the line is not. `groups` in the result still reports whatever
    survives, so a genuinely wide extra object shows up as a number instead of a
    silently halved hip.
    """
    idx = np.flatnonzero(hit)
    if len(idx) < 2:
        return hit
    starts = np.r_[0, np.flatnonzero(np.diff(idx) > 1) + 1]
    ends = np.r_[starts[1:], len(idx)]
    if len(starts) == 1:
        return hit                                     # one solid run: nothing to drop
    widths = ts[idx[ends - 1]] - ts[idx[starts]]
    keep = widths >= min_frac * widths.max()
    if keep.all():
        return hit
    out = np.zeros_like(hit)
    for s, e, k in zip(starts, ends, keep):
        if k:
            out[idx[s:e]] = True
    return out


def breadth(mask: np.ndarray, origin: np.ndarray, across: np.ndarray,
            half_len: float, n: int = 512) -> dict | None:
    """Width of `mask` across the line through `origin` along `across`, in pixels.

    `span` is the outer extent of everything the line touches, so a gap between the
    legs does not shrink it; `ink` is the filled length and `groups` the number of
    separate runs, which is what tells you the two apart. Over-sampling the line is
    safe - background adds nothing to the extent - so callers should pass a generous
    `half_len` and check `filled` afterwards.
    """
    ts = np.linspace(-half_len, half_len, n)
    xi = np.rint(origin[0] + ts * across[0]).astype(int)
    yi = np.rint(origin[1] + ts * across[1]).astype(int)
    inside = (xi >= 0) & (xi < mask.shape[1]) & (yi >= 0) & (yi < mask.shape[0])
    hit = np.zeros(n, bool)
    hit[inside] = mask[yi[inside], xi[inside]]
    hit = _drop_specks(hit, ts, 0.12)
    idx = np.flatnonzero(hit)
    if len(idx) == 0:
        return None
    groups = 1 + int(np.count_nonzero(np.diff(idx) > 1))
    return {"span": float(ts[idx[-1]] - ts[idx[0]]),
            "ink": float(len(idx) * (2 * half_len / n)),
            "groups": groups,
            "filled": float(len(idx) * (2 * half_len / n) / max(ts[idx[-1]] - ts[idx[0]], 1e-6))}


def axis_band(frame: dict, frac0: float, frac1: float, shape: tuple[int, int],
              center_x: float | None = None, half_width: float = 0.0) -> np.ndarray:
    """The slab of the body between two fractions of the shoulder->hip span.

    Built in the body's own frame rather than as image rows, which is the whole point: on
    a leaning or tilted person a row-based band drifts off the side of the torso and ends
    up measuring background. `docs/BODY_COVERAGE_FINDINGS.md` records the consequence -
    a midriff on a leaning body is a diagonal band, so every horizontal test missed it.

    `center_x` and `half_width` describe an optional image-space column window. Leave
    `center_x` as None to centre the slab on the body's axis, which is right for almost every
    caller. Passing a column shifts the slab in x, which on a leaning body also slides it
    sideways - so a column chosen for an upright person does not stay put.
    """
    span = frame["span"]
    up, across = frame["up"], frame["across"]
    f0, f1 = min(frac0, frac1), max(frac0, frac1)
    half_width = abs(float(half_width))
    depth = max(2, int(round((f1 - f0) * span) / 2) + 2)
    width = max(2, int(round(2 * half_width)))
    fr = np.linspace(f0, f1, depth)
    side = np.linspace(-1.0, 1.0, width) * half_width
    base = frame["shoulder_mid"][None, :] - up[None, :] * (fr * span)[:, None]   # axis point per frac
    # `center_x` is the column the axis should pass through at the MIDDLE of the band. With
    # it left None the slab simply follows the axis, which is what almost every caller wants.
    # For an upright body the axis column is the same at every fraction, so the shift is the
    # only difference and this returns exactly the rectangle a row-based band produced.
    off = 0.0 if center_x is None else center_x - (
        frame["shoulder_mid"][0] - up[0] * (0.5 * (f0 + f1) * span))
    x = base[:, 0, None] + across[0] * side[None, :] + off
    y = base[:, 1, None] + across[1] * side[None, :]
    xi = np.rint(x).astype(int)
    yi = np.rint(y).astype(int)
    m = np.zeros(shape, bool)
    ok = (xi >= 0) & (xi < shape[1]) & (yi >= 0) & (yi < shape[0])
    m[yi[ok], xi[ok]] = True
    return m


def _at(mask: np.ndarray, frame: dict, frac: float, half_band: float,
        pick: str, plateau_tol: float | None = None) -> dict | None:
    """The breadth at `frac` of the span, refined within +/-`half_band` of it.

    `pick` is "min" for the waist and "max" for the hip and shoulder. The refinement
    is local - 0.14 of the torso at most - which is the point: it follows the body a
    little without being able to wander onto a skirt hem the way a half-torso band can.

    The extremum is read as the CENTROID of the near-extreme samples, not as the single
    best one, and `spread` reports how far apart those samples were. That is not cosmetic.
    Measured across the 12 photos, the minimum is never a one-sample spike - smoothing would
    change nothing - but it is very often the bottom of a long flat stretch, where "the
    minimum" is a matter of noise:

        photo_0009   ... 451 443 434 430 421 413 404 404 408 417 434 460 ...   a real dip
        photo_0008   ... 583 568 552 547 542 542 542 537 542 542 547 547 ...   a straight tube

    photo_0008 flattens at 537-547 for ten samples and never recovers: it is a tube top, and
    there is no waist in that photo at all. Taking the argmin picks 537 over 547 - a 2%
    difference, i.e. nothing - and that noise then decides which side of the taxonomy's 0.85
    boundary the person falls on. Averaging the plateau gives a value that does not depend on
    which tied sample happened to be scanned first, and `spread` reports how far apart the tied
    samples were, which is what `body_shape` abstains on when it is large enough to matter.
    """
    across, up, span = frame["across"], frame["up"], frame["span"]
    samples = []
    for f in np.linspace(frac - half_band, frac + half_band, 15):
        origin = frame["shoulder_mid"] - up * (f * span)
        b = breadth(mask, origin, across, span * 1.2)
        if b is not None:
            samples.append((float(f), b))
    if not samples:
        return None

    vals = np.array([b["span"] for _, b in samples])
    best = vals.min() if pick == "min" else vals.max()
    tol = (PLATEAU_TOL if plateau_tol is None else float(plateau_tol)) * max(best, 1.0)
    tied = ([s for s, v in zip(samples, vals) if v <= best + tol] if pick == "min"
            else [s for s, v in zip(samples, vals) if v >= best - tol])
    # Read the reported fraction off the extreme sample rather than the centroid of the tied set.
    # On a plateau the two agree to a fraction of a percent and the centroid is the better answer.
    # On a taper they do not: the centroid of a plateau that runs to the band edge sits ON the
    # edge, which is what the band-edge check needs to see, and picking the extreme hides it.
    f_mid = float(samples[int(np.argmin(vals) if pick == "min" else np.argmax(vals))][0]) \
        if len(tied) == 1 else float(np.mean([f for f, _ in tied]))
    v_mid = float(np.mean([b["span"] for _, b in tied]))
    v_lo, v_hi = min(b["span"] for _, b in tied), max(b["span"] for _, b in tied)
    # `ink` and `groups` describe ONE row, so they come from the sample nearest the centroid rather
    # than from whichever tied sample happened to be scanned first. Reading them off tied[0] made
    # the run count depend on scan order, which is how turned bodies started failing the
    # structural check for a reason that had nothing to do with their measurement.
    rep = min(tied, key=lambda s: abs(s[0] - f_mid))
    # Which end of the band the extremum landed on, if either. For the waist a minimum sitting on
    # the band's edge means the band does not contain a turning point at all - the silhouette is
    # still narrowing when the band runs out - so the number is an artefact of where the search
    # stopped rather than a measurement. Returned rather than acted on here; `measure()` records it
    # and the inspector draws it, because whether that is fatal depends on what the caller is for.
    #
    # Asked of the extreme SAMPLE, not of the tied set: on a gentle taper many samples tie at once
    # and none of them individually sits on the edge, so asking the whole set would miss the case
    # this exists to catch.
    edge = None
    if pick == "min":
        # "Did the minimum land on the edge of the band?" is the wrong question, because the
        # tolerance groups a shallow taper into a plateau that straddles the band. The real
        # question is whether the band contains a TURNING POINT at all: a waist is a dip, so the
        # profile has to start coming back up inside the band. If it is still narrowing at the
        # far edge, the waist is somewhere past where the search stopped.
        #
        # Measured on photo_0026, the whole band narrows monotonically (655px -> 636px) and the
        # true narrowest point is well below it. Asking about the minimum's position said nothing
        # useful; asking about the slope said everything.
        n = len(vals)
        # Is the minimum attained at the far end of the band? Comparing VALUES rather than indices,
        # because a plateau at the edge makes argmin return its FIRST index - 12 of 15 on
        # photo_0026's taper, which every position test reads as comfortably interior.
        at_top = abs(vals[-1] - best) <= tol
        at_bottom = abs(vals[0] - best) <= tol
        if n > 3 and at_top and not at_bottom:
            edge = "top"                      # still narrowing when the band ran out
        elif n > 3 and at_bottom and not at_top:
            edge = "bottom"
    return dict(rep[1], span=v_mid, frac=round(f_mid, 4),
                spread=(v_hi - v_lo) / max(abs(v_mid), 1.0), band_edge=edge,
                plateau=len(tied), plateau_frac=(max(f for f, _ in tied) -
                                                min(f for f, _ in tied)))


def ratio_range(num: float, num_spread: float, den: float, den_spread: float) -> tuple[float, float]:
    """Worst-case interval for `num / den` given each one's relative spread.

    Deliberately pessimistic: the low numerator over the high denominator, and the reverse.
    A pessimistic interval is the right one to abstain with - being wrongly unsure costs a
    classification, being wrongly sure costs a wrong one.
    """
    n_lo, n_hi = num * (1.0 - abs(num_spread)), num * (1.0 + abs(num_spread))
    d_lo, d_hi = den * (1.0 - abs(den_spread)), den * (1.0 + abs(den_spread))
    if min(d_lo, d_hi) <= 0:
        return (0.0, float("inf"))
    # Min and max over all four corners. The extremes are the CROSS pairs - the widest ratio
    # is the largest numerator over the smallest denominator - so taking min/max of
    # n_lo/d_lo and n_hi/d_hi instead would quietly under-report the interval.
    corners = (n_lo / d_lo, n_lo / d_hi, n_hi / d_lo, n_hi / d_hi)
    return (min(corners), max(corners))


def silhouette_mask(labels: np.ndarray, hands: np.ndarray | None = None) -> np.ndarray:
    """The clothed form: person minus arms, hands and hair. This is the target "fit".

    Same definition `analyze_person` uses, kept here so a caller measuring body shape
    and a caller changing clothes agree on what the garment is fitted to. It is
    emphatically NOT a body mask - on a person in a skirt this returns the skirt - which
    is why it may only be measured with target="fit".
    """
    torso = (labels > 0) & ~np.isin(labels, [2, 14, 15])
    return torso & ~hands if hands is not None else torso


# The old name, kept so nothing written against it breaks.
body_mask = silhouette_mask


def measure(mask: np.ndarray, pose: dict, target: str = "fit",
            waist_frac: float | None = None, half_band: float | None = None,
            plateau_tol: float | None = None, foreshorten_min: float | None = None,
            anatomy: dict | None = None) -> dict:
    """View-invariant shoulder / waist / hip breadths, plus what had to be repaired.

    `target` decides what the numbers are allowed to be. "fit" measures the clothed form
    and is checked only for structure. "body" claims to describe the person, so it is
    held to `ANATOMY` - which means handing it `silhouette_mask()` produces violations
    instead of a confident wrong number. That failure is the intended behaviour, and it
    is why the two targets are never silently interchangeable.

    `foreshorten` gates centimetres only; it never gates shape.

    Every threshold is overridable per call. They are module constants so that one caller cannot
    quietly change what another one measures, and so the tuned values live in one place; but they are
    parameters as well because they are judgements rather than derivations, and the only honest way
    to settle one is to move it and watch which photos change. The inspection UI does exactly that -
    a slider here, a set of photos on the other end - and whatever it converges on is what should
    become the new constant. Left as None, the module default applies.
    """
    if target not in TARGETS:
        raise ValueError(f"target must be one of {TARGETS}, got {target!r}")
    waist_frac = WAIST_FRAC if waist_frac is None else float(waist_frac)
    half_band = HALF_BAND if half_band is None else float(half_band)
    plateau_tol = PLATEAU_TOL if plateau_tol is None else float(plateau_tol)
    foreshorten_min = FORESHORTEN_MIN if foreshorten_min is None else float(foreshorten_min)
    anatomy = ANATOMY if anatomy is None else anatomy
    # Each is checked as a NUMBER, not merely as a range, because a NaN or an infinity passes
    # every comparison below and then propagates into the arithmetic: the inspector's sliders send
    # raw browser values, and a NaN waist anchor would otherwise come back as a confident `nan`.
    for label, value in (("waist_frac", waist_frac), ("half_band", half_band),
                         ("plateau_tol", plateau_tol), ("foreshorten_min", foreshorten_min)):
        if not np.isfinite(value):
            raise ValueError(f"{label} must be a finite number, got {value!r}")
    if not 0.0 < waist_frac < 1.0 or not 0.0 < half_band < 0.5:
        raise ValueError(f"waist_frac must be in (0,1) and half_band in (0,0.5), got "
                         f"{waist_frac} and {half_band}")
    if not 0.0 <= plateau_tol < 1.0 or not 0.0 <= foreshorten_min < 2.0:
        raise ValueError(f"plateau_tol must be in [0,1) and foreshorten_min in [0,2), got "
                         f"{plateau_tol} and {foreshorten_min}")
    if pose is None:
        # Refuse rather than raise. `unmirror()` would dereference it on the next line, and a caller
        # with no pose - a tight crop, or a photo where the detector found nobody - deserves a
        # measurement it did not get, not a traceback in the middle of someone else's pipeline.
        return {"units": "pixels, measured across the body's own axis", "target": target,
                "note": "no pose - nothing to measure against", "usable": False}
    pose, flipped = unmirror(pose)
    out: dict = {"units": "pixels, measured across the body's own axis", "target": target}
    frame = axis_frame(pose)
    if frame is None:
        return {**out, "note": "shoulders or hips not visible - no body metrics", "usable": False}

    out["repaired_mirror"] = flipped
    out["shoulder_line_deg"] = round(shoulder_tilt_deg(pose), 1)
    out["torso_span"] = round(frame["span"], 1)

    for name, frac, pick in (("shoulder", SHOULDER_FRAC, "max"),
                             ("waist", waist_frac, "min"),
                             ("hip", HIP_FRAC, "max")):
        b = _at(mask, frame, frac, half_band, pick, plateau_tol)
        if b is None:
            out["note"] = f"no silhouette at the {name} line"
            out["usable"] = False
            return out
        if b.get("band_edge") and pick == "min":
            # The narrowest row in the band was ON its boundary, so the band does not contain a
            # turning point and the minimum is wherever the band stopped. The value may look
            # reasonable and still be meaningless - photo_0026 reads 155 px at a waist that is
            # 320 px wide, purely because the band ends before the silhouette turns around.
            out["waist_band_edge"] = True
            out[f"{name}_edge_side"] = b["band_edge"]
        out[name] = round(b["span"], 1)
        out[f"{name}_ink"] = round(b["ink"], 1)
        out[f"{name}_groups"] = b["groups"]
        out[f"{name}_frac"] = b["frac"]
        # How much the answer is worth: how far apart the plateau's samples were, and how far
        # along the body it reached. A long flat stretch has no single right answer, and this
        # is what lets `body_shape` decline to pick one.
        out[f"{name}_spread"] = round(b["spread"], 4)
        out[f"{name}_plateau"] = b["plateau"]
        out[f"{name}_plateau_frac"] = round(b["plateau_frac"], 4)

    s, w, h = out["shoulder"], out["waist"], out["hip"]
    out["waist_over_hip"] = round(w / h, 3)
    out["hip_over_shoulder"] = round(h / s, 3)
    out["waist_over_shoulder"] = round(w / s, 3)
    out["shoulder_over_hip"] = round(s / h, 3)
    # Intervals for the two ratios the taxonomy actually decides on, propagated from the
    # plateau spreads. Worst case for a ratio of two uncertain quantities is the low numerator
    # over the high denominator and the reverse; that is deliberately pessimistic, and the
    # point of it is to be pessimistic.
    out["waist_over_hip_range"] = [round(v, 3) for v in ratio_range(
        w, out["waist_spread"], h, out["hip_spread"])]
    out["shoulder_over_hip_range"] = [round(v, 3) for v in ratio_range(
        s, out["shoulder_spread"], h, out["hip_spread"])]

    # How much the turn foreshortens the breadths. Both numerator and denominator are
    # horizontal, so this is only meaningful as a *gate*, never as a shape input.
    out["foreshorten"] = round(abs(_pt(pose, 11)[0] - _pt(pose, 12)[0]) / frame["span"], 3)
    out["foreshorten_ok"] = bool(out["foreshorten"] >= foreshorten_min)
    out["thresholds"] = {"waist_frac": waist_frac, "half_band": half_band,
                         "plateau_tol": plateau_tol, "foreshorten_min": foreshorten_min}

    out["violations"] = plausibility(out, target, anatomy)
    out["usable"] = not out["violations"]
    return out


def measure_body(source: "PIL.Image.Image | str | Path | np.ndarray", pose: dict,
                 target: str = "body", close_frac: float | None = None,
                 device: str | None = None, **thresholds) -> dict:
    """`measure()` on a mask of the PERSON, built from Sapiens' 28 body parts.

    This is the supported way to answer target "body" from a photo. `measure()` itself is
    unchanged and still takes a mask; the point of this wrapper is that the mask you need for
    a body is not one the clothes parser can give you. Measured on the 12 photos in
    `outputs/train_analysis`, `measure(silhouette_mask(...), target="body")` is usable on
    **0 of 12** and this path is usable on **6 of 12** - the other six are refused by
    `plausibility()`, which is the right answer for a person in a dress (see
    `body_mask_sapiens.py` for the rules and the per-photo reasons).

    `source` is anything `body_mask_sapiens.part_map()` accepts: a PIL image, a path, a
    (28, H, W) array of Sapiens probabilities, or an already-computed (H, W) class map. An
    array is the cheap path - it needs no checkpoint and no GPU, and it is what a caller that
    already ran `analyze_person --parser sapiens` should pass.

    The pose must be in the same pixel space as `source`; a mismatch is reported rather than
    measured, because a mask sampled at the wrong scale gives confidently wrong breadths.

    The result carries `mask_source` and `licence`, because the mask comes from Meta Sapiens
    which is **CC-BY-NC-4.0, non-commercial use only**. A body measurement that reaches a
    customer has to be able to see that from the number's own record, not from a docstring
    somebody has to remember.
    """
    import body_mask_sapiens  # noqa: PLC0415  (4.5 GB of weights must not load on import)

    mask = body_mask_sapiens.body_mask(
        source, pose,
        body_mask_sapiens.CLOSE_FRAC if close_frac is None else close_frac,
        device)
    out = measure(mask, pose, target=target, **thresholds)
    out["mask_source"] = "Meta Sapiens-1B body parts via body_mask_sapiens.body_mask"
    out["licence"] = body_mask_sapiens.LICENCE_MARKER
    out["non_commercial"] = body_mask_sapiens.NON_COMMERCIAL

    # A pose from a different photo, or from a different scale of this one, would still be
    # measured - the sampling lines would just land somewhere else on the mask. The shoulders
    # and hips are the two points the whole frame is built from, so those are the two checked.
    frame = axis_frame(unmirror(pose)[0])
    if frame is not None:
        h, w = mask.shape
        outside = [p for p in (frame["shoulder_mid"], frame["hip_mid"])
                   if not (0 <= p[0] < w and 0 <= p[1] < h)]
        if outside:
            out["usable"] = False
            out["note"] = (f"the pose's shoulders/hips fall outside the {w}x{h} mask - the pose "
                           "and the photo are not in the same pixel space")
    return out


def body_licence() -> str:
    """The licence line a caller must pass on when it reports a body measurement."""
    import body_mask_sapiens  # noqa: PLC0415

    return body_mask_sapiens.licence_notice()


def plausibility(m: dict, target: str = "body", anatomy: dict | None = None) -> list[str]:
    """Measurements that do not stand up, for the target that was asked for.

    The structural check always applies: a line split into several runs means the mask
    does not hold one clean torso, whatever the target is. The `ANATOMY` bounds apply
    only to target "body", because a skirt is a real thing to measure under "fit" and an
    impossible thing to measure under "body".

    Returns strings rather than raising, because a caller usually wants to report the
    problem next to the numbers instead of losing them.
    """
    bad: list[str] = []
    bounds = ANATOMY if anatomy is None else anatomy
    if target == "body":
        for key, (lo, hi) in bounds.items():
            if key in m and not (lo <= m[key] <= hi):
                bad.append(f"{key}={m[key]} outside {lo}-{hi} for a body")
    if m.get("groups", 1) and m.get("shoulder_groups", 1) > 2:
        bad.append(f"shoulder line is split into {m['shoulder_groups']} runs - arms not excluded?")
    if "hip_groups" in m and m["hip_groups"] > 2:
        bad.append(f"hip line is split into {m['hip_groups']} runs")
    return bad


def body_shape(m: dict) -> dict:
    """Name the shape from shoulder / waist / hip breadths, and show the working.

    Two breadth ratios decide it: `shoulder/hip` (are the shoulders and hips even) and
    `waist/hip` (is there a waist at all). A waist counts as defined at 0.85, shoulders
    and hips count as even between 0.90 and 1.05. Outside those bands the name follows
    directly, so every measurement lands on a shape rather than on "undefined".

    This taxonomy is a convention, not a measurement, and `rule` is returned with
    `shape` so the working can be read before the word is trusted. Two known problems,
    both inherited from the convention rather than from the measurement: "diamond" is
    not emitted because in a single 2D photo it is an hourglass with wider hips and
    nothing here separates them, and the boundaries between the middle three shapes are
    drawn by eye. Returns `undefined` when the numbers do not stand up.

    It also returns `indeterminate` when a boundary falls INSIDE the measurement's own
    uncertainty, which is a different failure and worth telling apart. The boundaries are
    drawn to two decimal places while the waist is a flat stretch read to a few percent, so
    on a real photo the deciding ratio routinely lands within its own error bar. Naming a
    shape there is a coin toss presented as a result. Measured on the 12 photos of one
    person: photo_0008 reads waist/hip 0.84 with a 2.8% plateau spread, so the interval is
    0.82-0.87 and straddles the 0.85 that decides whether a waist exists at all.
    """
    if not m.get("usable"):
        return {"shape": "undefined", "rule": "measurements not usable: "
                + "; ".join(m.get("violations", ["no measurement"]))}
    s, w, h = m["shoulder"], m["waist"], m["hip"]
    sh, wh = s / h, w / h
    rule = f"shoulder/hip={sh:.2f}, waist/hip={wh:.2f}"

    # Would the answer change if the measurement were a little off? If a boundary sits inside
    # the interval, the measurement cannot resolve which side it is on, so say so.
    wa = m.get("waist_over_hip_range") or [wh, wh]
    sa = m.get("shoulder_over_hip_range") or [sh, sh]
    for value, span, edges, what in ((wh, wa, (0.85,), "whether a waist is defined"),
                                     (sh, sa, (0.90, 1.05), "whether shoulders and hips are even")):
        for edge in edges:
            if span[0] <= edge <= span[1]:
                return {"shape": "indeterminate",
                        "rule": f"{rule} but the measurement spans {span[0]:.2f}-{span[1]:.2f}, "
                                f"which crosses the {edge} that decides {what}. The waist is a flat "
                                f"stretch here, so this photo cannot resolve it either way"}

    if wh > 0.85:                                   # no real waist definition
        if sh < 0.95:
            return {"shape": "apple", "rule": rule + " - waist as wide as the hips, shoulders narrower"}
        return {"shape": "rectangle", "rule": rule + " - waist as wide as the hips, shoulders even or wider"}
    if sh >= 1.05:
        return {"shape": "inverted triangle", "rule": rule + " - defined waist, shoulders over the hips"}
    if sh <= 0.90:
        return {"shape": "pear", "rule": rule + " - defined waist, hips over the shoulders"}
    return {"shape": "hourglass", "rule": rule + " - defined waist, shoulders and hips even"}
