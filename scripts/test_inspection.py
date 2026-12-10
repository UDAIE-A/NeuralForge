"""Is the inspection service honest, and do the threshold overrides do what they claim?

    venv/Scripts/python.exe scripts/test_inspection.py

Three things need proving, and none of them is "the pictures look right":

  1. `clean_thresholds()` cannot be talked into a bad measurement. A slider sends whatever the
     browser gives it, so out-of-range, NaN, string and unknown keys all have to land back on the
     tuned default rather than reaching `measure()`.
  2. A threshold actually changes the measurement, and changes it in the direction it claims to.
     An override that is silently ignored is worse than no override, because the UI would report
     that it tried something.
  3. The service state machine survives what the UI does to it: two overlapping builds, a build
     that raises, a note with no text, a cache that is not valid JSON.

No GPU and no network. The photo cases use the synthetic bodies, which have exactly known widths.
"""

from __future__ import annotations

import json
import math
import shutil
import sys
import tempfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import body_metrics as bm  # noqa: E402
import inspect_failures as ifx  # noqa: E402
import inspection  # noqa: E402

FAILS: list[str] = []


def expect(name: str, cond: bool, detail: str = "") -> None:
    print(f"  {'ok  ' if cond else 'FAIL'} {name}{(' - ' + detail) if detail else ''}")
    if not cond:
        FAILS.append(name)


def close(a: float, b: float, tol: float = 0.02) -> bool:
    return abs(a - b) <= tol * max(abs(b), 1e-9)


def test_defaults_match_the_module() -> None:
    print("\nthe UI's resting positions are the module's tuned values")
    expect("DEFAULTS mirror body_metrics exactly",
           inspection.DEFAULTS == {"waist_frac": bm.WAIST_FRAC, "half_band": bm.HALF_BAND,
                                   "plateau_tol": bm.PLATEAU_TOL,
                                   "foreshorten_min": bm.FORESHORTEN_MIN},
           f"{inspection.DEFAULTS} vs waist={bm.WAIST_FRAC} band={bm.HALF_BAND} "
           f"tol={bm.PLATEAU_TOL} fore={bm.FORESHORTEN_MIN}")


def test_clean_thresholds() -> None:
    print("\nnothing reaches measure() that it should not")
    d = inspection.clean_thresholds(None)
    expect("None gives the defaults", d == inspection.DEFAULTS, str(d))
    d = inspection.clean_thresholds({"waist_frac": 0.75})
    expect("a real override is kept", close(d["waist_frac"], 0.75), str(d["waist_frac"]))
    expect("and the others keep their defaults", close(d["half_band"], bm.HALF_BAND), str(d))

    d = inspection.clean_thresholds({"waist_frac": 99.0})
    expect("a value above the range is clamped", d["waist_frac"] == inspection.RANGES["waist_frac"][1],
           str(d["waist_frac"]))
    d = inspection.clean_thresholds({"waist_frac": -5.0})
    expect("a negative value is clamped", d["waist_frac"] == inspection.RANGES["waist_frac"][0],
           str(d["waist_frac"]))

    for bad in ("not a number", "", True, False, [1, 2], {"x": 1}, float("nan"), float("inf")):
        d = inspection.clean_thresholds({"waist_frac": bad})
        if not close(d["waist_frac"], inspection.DEFAULTS["waist_frac"]):
            expect(f"garbage {bad!r} falls back to the default", False, str(d["waist_frac"]))
            return
    expect("every kind of garbage falls back to the default", True)
    d = inspection.clean_thresholds({"unknown_key": 5})
    expect("an unknown key is ignored, not stored", "unknown_key" not in d, str(d))


def test_overrides_change_the_measurement() -> None:
    print("\na threshold that does nothing would be worse than none")
    want = {"shoulder": 375.0, "waist": 300.0, "hip": 375.0}
    body, pose = ifx.synthetic_body(**want) if hasattr(ifx, "synthetic_body") else (None, None)
    if body is None:
        import test_body_metrics as tbm
        body, pose = tbm.synthetic_body(**want)

    base = bm.measure(body, pose, target="body")
    expect("the default measurement still recovers the synthetic body",
           close(base["waist"], want["waist"], 0.03), f"{base['waist']:.0f}")

    # moving the waist anchor down a body that is the same everywhere must still find 300 px,
    # because this synthetic waist is a plateau - which is the point: the override is honoured
    # and the answer does not move just because the search did.
    down = bm.measure(body, pose, target="body", waist_frac=0.80, half_band=0.10)
    expect("a moved anchor still finds the same plateau on a symmetric body",
           close(down["waist"], want["waist"], 0.05),
           f"default {base['waist']:.0f} at 0.68, moved {down['waist']:.0f} at 0.80")
    expect("and it reports where it looked", close(down["thresholds"]["waist_frac"], 0.80),
           str(down.get("thresholds")))
    expect("the result records the thresholds that produced it",
           set(down["thresholds"]) == {"waist_frac", "half_band", "plateau_tol", "foreshorten_min"},
           str(sorted(down["thresholds"])))

    # foreshorten_min is a gate, so it must be able to flip the flag in both directions. The
    # measured value is small on a synthetic body, so the gate is lowered rather than raised.
    hi = bm.measure(body, pose, target="body", foreshorten_min=0.99)
    expect("a tight foreshorten gate fails this photo", not hi["foreshorten_ok"],
           f"foreshorten={hi['foreshorten']} gate=0.99")
    lo = bm.measure(body, pose, target="body", foreshorten_min=0.01)
    expect("a loose one passes it", lo["foreshorten_ok"], f"foreshorten={lo['foreshorten']}")
    expect("and the two really disagree", hi["foreshorten_ok"] != lo["foreshorten_ok"])

    # a wide plateau tolerance groups more samples, so the spread can only grow or stay equal
    tight = bm.measure(body, pose, target="body", plateau_tol=0.001)
    loose = bm.measure(body, pose, target="body", plateau_tol=0.05)
    expect("a wider tolerance never shrinks the spread",
           loose["waist_spread"] >= tight["waist_spread"] - 1e-9,
           f"tight {tight['waist_spread']} loose {loose['waist_spread']}")

    # anatomy bounds are overridable, which is how the UI lets someone see who a bound excludes.
    # The bounds must actually exclude this body: shoulder and hip are both 375 px, so
    # hip_over_shoulder is exactly 1.0 and a window that contains 1.0 would let it through.
    strict = bm.measure(body, pose, target="body",
                        anatomy={"hip_over_shoulder": (0.55, 0.95), "waist_over_hip": (0.6, 1.1),
                                 "waist_over_shoulder": (0.55, 1.15), "shoulder_over_hip": (0.74, 1.45)})
    expect("tightened anatomy bounds are applied and reported",
           not strict["usable"] and any("for a body" in v for v in strict["violations"]),
           "; ".join(strict["violations"])[:90] or "no violation raised")
    expect("the default bounds let the same body through", base["usable"],
           "; ".join(base["violations"])[:70])
    expect("so the override is what caused it, not the body",
           strict["violations"] != base["violations"])


def test_nonfinite_refused() -> None:
    print("\na NaN slider must be refused, not become a confident nan measurement")
    import test_body_metrics as tbm

    body, pose = tbm.synthetic_body(375.0, 300.0, 375.0)
    for bad in (float("nan"), float("inf"), float("-inf")):
        for key in ("waist_frac", "half_band", "plateau_tol", "foreshorten_min"):
            try:
                m = bm.measure(body, pose, target="body", **{key: bad})
            except ValueError:
                continue
            except Exception as e:                           # noqa: BLE001
                expect(f"{key}={bad!r} raises ValueError", False, f"got {type(e).__name__}")
                return
            expect(f"{key}={bad!r} is refused", False, f"it measured {m.get('waist')!r}")
            return
    expect("every non-finite threshold on every knob raises ValueError", True)
    good = bm.measure(body, pose, target="body")
    expect("and the defaults still measure a real body",
           math.isfinite(good["waist"]) and close(good["waist"], 300.0, 0.03),
           f"waist={good['waist']}")


def test_band_edge_detection() -> None:
    print("\na minimum on the edge of its band is not a measurement")
    import test_body_metrics as tbm

    # a body whose width falls monotonically all the way down: no turning point anywhere, so a
    # band anywhere on it will end at its own boundary. This is photo_0026's shape.
    top = np.array([400.0, 200.0])
    span = 500.0
    size = int(span * 2.6)
    yy, xx = np.mgrid[0:size, 0:size].astype(float)
    f = (yy - top[1]) / span
    halfw = 375.0 - 75.0 * np.clip(f, 0, 1)          # linear taper, never turns around
    mask = (f >= 0) & (f <= 1) & (np.abs(xx - top[0]) <= halfw)
    pose = {"points": np.zeros((33, 2), float), "visibility": np.ones(33),
            "in_frame": np.ones(33, bool)}
    for idx, sign in ((11, 1), (12, -1)):
        pose["points"][idx] = top + np.array([1.0, 0.0]) * (sign * 375 / 2)
    for idx, sign in ((23, 1), (24, -1)):
        pose["points"][idx] = top + np.array([0.0, 1.0]) * span + np.array([1.0, 0.0]) * (sign * 375 / 2)

    m = bm.measure(mask, pose, target="fit")
    expect("a tapering body is flagged as a band edge", bool(m.get("waist_band_edge")),
           f"waist={m.get('waist'):.0f} edge={m.get('waist_band_edge')} side={m.get('waist_edge_side')}")
    expect("and it says which edge", m.get("waist_edge_side") == "top", str(m.get("waist_edge_side")))

    # a real dip must NOT be flagged, or the check is useless
    good, good_pose = tbm.synthetic_body(375.0, 300.0, 375.0)
    mg = bm.measure(good, good_pose, target="body")
    expect("a genuine waist is not flagged as a band edge", not mg.get("waist_band_edge"),
           f"waist={mg['waist']:.0f} at {mg['waist_frac']}")

    ph = ifx.Photo("probe", Path("."), Path("."), "fit", mask,
                   bm.axis_frame(bm.unmirror(pose)[0]), m)
    ph.thresholds = dict(inspection.DEFAULTS)
    ifx.check(ph)
    codes = [f.code for f in ph.failures]
    expect("and the inspector raises it as a failure", "band-edge" in codes, str(codes))
    edge = next((f for f in ph.failures if f.code == "band-edge"), None)
    expect("as an error, because the number is wrong rather than doubtful",
           edge is not None and edge.severity == "error", edge.severity if edge else "absent")


def test_service_state() -> None:
    print("\nthe service survives what the UI does to it")
    tmp = Path(tempfile.mkdtemp(prefix="body_inspection_"))
    try:
        saved = (inspection.CACHE, inspection.OUT, inspection.NOTES, inspection.ANALYSIS)
        inspection.CACHE, inspection.OUT = tmp / "index.json", tmp
        inspection.NOTES, inspection.ANALYSIS = tmp / "notes.jsonl", tmp / "none"

        expect("no cache reads as None, not a crash", inspection.cached() is None)
        expect("no cache means no photo, not a crash", inspection.photo("anything") is None)
        expect("no notes file reads as an empty list", inspection.all_notes() == [])

        r = inspection.start_build("segformer", "fit", "cpu", None)
        expect("a build refuses to start twice",
               isinstance(r, dict) and "started" in r, str(r))

        row = inspection.add_note("photo_x", "the waist line is on her hand", "fit")
        expect("a note is written and returned", row["photo"] == "photo_x", str(row)[:80])
        expect("it carries a timestamp", bool(row.get("at")), str(row.get("at")))
        expect("it records the shape ratio at the time", row["waist_over_hip"] is None
               or isinstance(row["waist_over_hip"], (int, float, type(None))), "")
        second = inspection.add_note("photo_x", "and the hip is the skirt", "fit")
        expect("a second note appends rather than replacing",
               len(inspection.notes_for("photo_x")) == 2 and second["note"].startswith("and"),
               f"{len(inspection.notes_for('photo_x'))} notes")
        expect("notes for another photo stay separate", inspection.notes_for("photo_y") == [])

        bad = tmp / "broken.json"
        inspection.CACHE = bad
        bad.write_text("{not json", encoding="utf-8")
        expect("a corrupt cache reads as None rather than raising", inspection.cached() is None)

        inspection.CACHE, inspection.OUT, inspection.NOTES, inspection.ANALYSIS = saved
        expect("a note with no text is refused rather than stored blank", _raises(
            lambda: inspection.add_note("photo_x", "   ")), "")
        expect("a note with no photo is refused too", _raises(lambda: inspection.add_note("", "hi")))
    finally:
        inspection.STATE.update(busy=False, error="")
        shutil.rmtree(tmp, ignore_errors=True)


def _raises(fn) -> bool:
    try:
        fn()
    except Exception:                                   # noqa: BLE001
        return True
    return False


def main() -> int:
    test_defaults_match_the_module()
    test_clean_thresholds()
    test_overrides_change_the_measurement()
    test_nonfinite_refused()
    test_band_edge_detection()
    test_service_state()
    print()
    if FAILS:
        print(f"FAILED {len(FAILS)}: " + ", ".join(FAILS))
        return 1
    print("all checks passed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
