"""Is the body-shape scorer any good, and will it admit when there is nothing to score?

    venv/Scripts/python.exe scripts/test_body_dataset.py

Everything is checked against GROUND TRUTH, which is the whole reason the synthetic generator
exists. `body_dataset.generate()` draws bodies whose shoulder / waist / hip breadths are known
exactly and writes them in the layout `analyze_person.py` writes, so the scorer reads them through
the identical code path it uses for real photos. Three things then have to hold:

  1. the scorer recovers the true shape of those bodies, at a high rate
  2. it REFUSES to produce an accuracy on a set that cannot support one - the 12 photos of one
     person in outputs/train_analysis being the real case, not an invented one
  3. the validator rejects labels that are malformed, outside the taxonomy, or duplicated, and
     reports a label/measurement disagreement as a conflict instead of quietly picking a winner

The synthetic bodies are not a model of people. They prove the scorer is wired correctly; they say
nothing about whether the taxonomy matches real bodies, which is what real photos are for.
"""

from __future__ import annotations

import contextlib
import io
import json
import shutil
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import body_dataset as bd  # noqa: E402
from body_dataset import INDETERMINATE, SHAPES, UNDEFINED  # noqa: E402
from body_metrics import body_shape  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
REAL_ANALYSIS = ROOT / "outputs" / "train_analysis"
FAILS: list[str] = []


def check(name: str, got: float, want: float, tol: float = 0.02) -> None:
    ok = abs(got - want) <= tol * want
    print(f"  {'ok  ' if ok else 'FAIL'} {name}: got {got:.1f}, want {want:.1f} (+-{tol:.0%})")
    if not ok:
        FAILS.append(name)


def expect(name: str, cond: bool, detail: str = "") -> None:
    print(f"  {'ok  ' if cond else 'FAIL'} {name}{(' - ' + detail) if detail else ''}")
    if not cond:
        FAILS.append(name)


def codes(rep: bd.Report, severity: str | None = None) -> set[str]:
    return {f.code for f in rep.findings if severity is None or f.severity == severity}


def tmp_dir() -> Path:
    return Path(tempfile.mkdtemp(prefix="body_dataset_"))


# ---------------------------------------------------------------- taxonomy

def test_taxonomy_matches_the_classifier() -> None:
    """SHAPES must be exactly what body_shape() can emit.

    If body_metrics gains, drops or renames a shape, this dataset format has to follow or it will
    start rejecting valid labels and accepting invalid ones. A list of strings cannot notice that on
    its own.
    """
    print("\nthe label taxonomy and body_shape() agree")
    emitted = {body_shape({"usable": False, "violations": ["nothing measured"]})["shape"]}
    for w in np.linspace(0.55, 1.15, 25):                     # waist/hip
        for s in np.linspace(0.60, 1.40, 25):                 # shoulder/hip
            m = {"usable": True, "shoulder": s * 100.0, "waist": w * 100.0, "hip": 100.0}
            emitted.add(body_shape(m)["shape"])
    expect("body_shape emits exactly the 5 shapes plus the two refusals",
           emitted == set(SHAPES) | {UNDEFINED, INDETERMINATE},
           f"emits {sorted(emitted)}")
    expect("every declared shape is one body_shape can emit", set(SHAPES) <= emitted)

    for shape in SHAPES:
        wh = sum(bd.SHAPE_REGIONS[shape]["waist_over_hip"]) / 2
        sh = sum(bd.SHAPE_REGIONS[shape]["shoulder_over_hip"]) / 2
        got = body_shape({"usable": True, "shoulder": sh * 100, "waist": wh * 100, "hip": 100.0})
        expect(f"{shape} region really classifies as {shape}", got["shape"] == shape,
               f"w/h={wh:.2f} s/h={sh:.2f} -> {got['shape']}")


def test_shape_calling_is_normalised() -> None:
    print("\nspellings a person actually types are folded, vague ones are not")
    for written, want in (("pear", "pear"), ("PEAR", "pear"), ("inverted_triangle", "inverted triangle"),
                          ("Inverted-Triangle", "inverted triangle"), ("triangle", "inverted triangle")):
        expect(f"{written!r} -> {want!r}", bd.normalise_shape(written) == want,
               str(bd.normalise_shape(written)))
    for bad in ("diamond", "slim", "curvy", "plus size", "", None, 3):
        expect(f"{bad!r} is not a class", bd.normalise_shape(bad) is None)


# ---------------------------------------------------------------- row schema

def write_labels(path: Path, rows: list[dict]) -> Path:
    path.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    return path


def test_row_schema(tmp: Path) -> None:
    """Every malformed row is rejected with a message that says what is wrong with it.

    The messages matter as much as the rejections: a validator that says "invalid dataset" makes
    the person labelling photos guess, and a wrong guess about a label file is how a set of 12
    photos of one person ends up looking like a dataset.
    """
    print("\nmalformed rows are rejected, with a reason")
    good = {"photo": "a.jpg", "subject": "s1", "shape": "pear"}
    cases = [
        ("shape not in the taxonomy", {**good, "shape": "diamond"}, "not one of"),
        ("undefined is not a class", {**good, "shape": "undefined"}, "not one of"),
        ("vague word is not a class", {**good, "shape": "curvy"}, "not one of"),
        ("missing subject", {"photo": "a.jpg", "shape": "pear"}, "missing required field"),
        ("missing photo", {"subject": "s1", "shape": "pear"}, "missing required field"),
        ("missing shape", {"photo": "a.jpg", "subject": "s1"}, "missing required field"),
        ("bad target", {**good, "target": "torso"}, "target must be"),
        ("confidence out of range", {**good, "confidence": 3}, "confidence must be"),
        ("cm missing a key", {**good, "measurements": {"shoulder_cm": 38, "waist_cm": 70}},
         "missing hip_cm"),
        ("cm not a number", {**good, "measurements": {"shoulder_cm": "wide", "waist_cm": 70,
                                                      "hip_cm": 95}}, "must be numbers"),
        ("implausible cm", {**good, "measurements": {"shoulder_cm": 8, "waist_cm": 70, "hip_cm": 9}},
         "implausible"),
        ("row is not an object", ["a", "list"], "must be a JSON object"),
    ]
    for name, row, want in cases:
        p = write_labels(tmp / "row.jsonl", [good, row])
        rows, rejects, problems = bd.load_labels(p)
        ok = len(rejects) == 1 and want in (rejects[0].note or "") and len(rows) == 1
        expect(f"{name}: rejected", ok,
               (rejects[0].note or "no message")[:110] if rejects else "not rejected")
    expect("a good row survives next to a bad one", len(rows) == 1 and rows[0].shape == "pear")

    p = tmp / "broken.jsonl"
    p.write_text('{"photo": "a.jpg", "subject": "s1", "shape": "pear"}\n'
                 "{not json at all\n"
                 "# a comment line is free\n"
                 "\n", encoding="utf-8")
    rows, rejects, problems = bd.load_labels(p)
    expect("invalid JSON is rejected, not fatal", len(rows) == 1 and len(rejects) == 1
           and "invalid JSON" in rejects[0].note, str(rejects[0].note if rejects else ""))
    expect("a rejected row makes the whole file unscoreable",
           not bd.validate_labels(rows, rejects, problems).scorable)

    p = write_labels(tmp / "extra.jsonl", [{**good, "pose_note": "hand on hip"}])
    rows, _, _ = bd.load_labels(p)
    expect("an unknown field is kept, not silently dropped",
           rows[0].extra.get("pose_note") == "hand on hip", str(rows[0].extra))


def test_set_level_traps(tmp: Path) -> None:
    """The dataset-level checks, which is where "12 photos of one person" is caught."""
    print("\nset-level traps")
    # 12 photos, one subject, one shape. Every row is well-formed.
    rows = [{"photo": f"p{i:02d}.jpg", "subject": "only_person", "shape": "pear"} for i in range(12)]
    p = write_labels(tmp / "one_person.jsonl", rows)
    rep = bd.validate_labels(*bd.load_labels(p)[:2], bd.load_labels(p)[2])
    expect("12 well-formed photos of ONE person is rejected", "too-few-subjects" in codes(rep, "error"),
           str(sorted(codes(rep))))
    msg = next(f.message for f in rep.findings if f.code == "too-few-subjects")
    expect("the message says how many people, not just 'invalid'", "1 distinct subject" in msg, msg)
    expect("the fix names the thing to do", "different people" in
           next(f.action for f in rep.findings if f.code == "too-few-subjects"))
    expect("a set that thin is not scorable", not rep.scorable)

    # the same 12 photos spread over 12 different people, but still one shape
    rows = [{"photo": f"p{i:02d}.jpg", "subject": f"s{i}", "shape": "pear"} for i in range(12)]
    p = write_labels(tmp / "one_class.jsonl", rows)
    rep = bd.validate_labels(*bd.load_labels(p)[:2], bd.load_labels(p)[2])
    expect("12 people wearing one shape is rejected too",
           {"thin-classes", "missing-classes"} & codes(rep, "error") != set()
           or "missing-classes" in codes(rep),
           str(sorted(codes(rep))))

    # a healthy set: 5 shapes x 3 subjects x 3 photos
    rows = [{"photo": f"{shape}_{subj}_{k}.jpg", "subject": f"{shape}_{subj}", "shape": shape,
             "confidence": 0.9} for shape in SHAPES for subj in range(3) for k in range(3)]
    p = write_labels(tmp / "healthy.jsonl", rows)
    rep = bd.validate_labels(*bd.load_labels(p)[:2], bd.load_labels(p)[2])
    expect("a healthy 45-photo / 15-subject set has no errors", not rep.errors,
           str(sorted(codes(rep, "error"))))
    expect("and is scorable", rep.scorable)

    # one subject given two shapes
    rows = [{"photo": f"a{i}.jpg", "subject": "s1", "shape": SHAPES[i % 5]} for i in range(10)]
    p = write_labels(tmp / "two_shapes.jsonl", rows)
    rep = bd.validate_labels(*bd.load_labels(p)[:2], bd.load_labels(p)[2])
    expect("one person cannot have two shapes", "subject-shape-conflict" in codes(rep, "error"),
           str(sorted(codes(rep))))

    # duplicate photo
    rows = [{"photo": "a.jpg", "subject": "s1", "shape": "pear"},
            {"photo": "a.jpg", "subject": "s2", "shape": "apple"}]
    p = write_labels(tmp / "dupe.jsonl", rows)
    rep = bd.validate_labels(*bd.load_labels(p)[:2], bd.load_labels(p)[2])
    f = next((f for f in rep.findings if f.code == "duplicate-photo"), None)
    expect("a photo labelled twice is rejected", f is not None and f.severity == "error")
    expect("the message names both lines and both labels",
           f is not None and "1" in f.message and "2" in f.message and "pear" in f.message
           and "apple" in f.message, f.message if f else "")

    # class imbalance
    rows = [{"photo": f"{i}.jpg", "subject": f"s{i}", "shape": "pear"} for i in range(24)]
    rows += [{"photo": f"r{i}.jpg", "subject": f"r{i}", "shape": "rectangle"} for i in range(2)]
    rows += [{"photo": f"a{i}.jpg", "subject": f"a{i}", "shape": "apple"} for i in range(2)]
    rows += [{"photo": f"h{i}.jpg", "subject": f"h{i}", "shape": "hourglass"} for i in range(2)]
    rows += [{"photo": f"t{i}.jpg", "subject": f"t{i}", "shape": "inverted triangle"} for i in range(2)]
    p = write_labels(tmp / "imbalance.jsonl", rows)
    rep = bd.validate_labels(*bd.load_labels(p)[:2], bd.load_labels(p)[2])
    expect("a 24:2 class imbalance is flagged", "class-imbalance" in codes(rep, "warning"),
           str(sorted(codes(rep))))

    # one person per class
    rows = [{"photo": f"{shape}_{i}.jpg", "subject": "solo", "shape": shape} for shape in SHAPES
            for i in range(4)]
    p = write_labels(tmp / "solo.jsonl", rows)
    rep = bd.validate_labels(*bd.load_labels(p)[:2], bd.load_labels(p)[2])
    expect("every class being one person is flagged", "one-person-per-class" in codes(rep, "warning"),
           str(sorted(codes(rep))))

    # mixed targets inside one subject
    rows = [{"photo": f"{i}.jpg", "subject": "s1", "shape": "pear",
             "target": "fit" if i % 2 else "body"} for i in range(6)]
    p = write_labels(tmp / "mixed_target.jsonl", rows)
    rep = bd.validate_labels(*bd.load_labels(p)[:2], bd.load_labels(p)[2])
    expect("mixing fit and body for one person is flagged",
           "subject-target-conflict" in codes(rep, "warning"), str(sorted(codes(rep))))

    # recorded cm that contradicts the label
    rows = [{"photo": "a.jpg", "subject": "s1", "shape": "pear",
             "measurements": {"shoulder_cm": 48.0, "waist_cm": 30.0, "hip_cm": 40.0}}]
    p = write_labels(tmp / "cm.jsonl", rows)
    rep = bd.validate_labels(*bd.load_labels(p)[:2], bd.load_labels(p)[2])
    expect("recorded cm that contradicts the label is a conflict",
           "cm-label-conflict" in codes(rep, "warning"), str(sorted(codes(rep))))
    f = next((f for f in rep.findings if f.code == "cm-label-conflict"), None)
    expect("and it says which side disagrees", f is not None and "inverted triangle" in f.message,
           f.message if f else "")


def test_cm_and_pixels_agree() -> None:
    """The cm shortcut must classify exactly as the pixel path does, or it is a second taxonomy."""
    print("\ncm ground truth classifies the same way pixels do")
    for shape in SHAPES:
        wh = sum(bd.SHAPE_REGIONS[shape]["waist_over_hip"]) / 2
        sh = sum(bd.SHAPE_REGIONS[shape]["shoulder_over_hip"]) / 2
        cm = {"waist_cm": wh * 96.0, "hip_cm": 96.0, "shoulder_cm": sh * 96.0}
        expect(f"cm -> {shape}", bd.shape_from_cm(cm)["shape"] == shape, bd.shape_from_cm(cm)["rule"])


# ---------------------------------------------------------------- the synthetic set

def test_synthetic_set_scores_itself(tmp: Path) -> None:
    """The end-to-end claim: on bodies whose shape is known exactly, the scorer is right.

    Anything less than a clean rate here means the measurement, the target routing or the scoring
    arithmetic is wrong - and there is no such thing as a real photo to find out with.
    """
    print("\nsynthetic set with known truth, scored end to end")
    out = tmp / "synth"
    t0 = time.time()
    labels = bd.generate(out, seed=7, subjects_per_shape=4)
    print(f"  generated {len(bd.load_labels(labels)[0])} rows into {out} in {time.time() - t0:.0f}s")
    lines = [l for l in labels.read_text(encoding="utf-8").splitlines()
             if l.strip() and not l.startswith("#")]

    rows = bd.load_labels(labels)[0]
    shapes_present = {r.shape for r in rows}
    expect("every shape is in the set", shapes_present == set(SHAPES), str(sorted(shapes_present)))
    expect("more than one subject per shape",
           min(len({r.subject for r in rows if r.shape == s}) for s in SHAPES) >= 3)
    expect("both targets are used", {r.target for r in rows} == {"fit", "body"})
    expect("some photos are mirrored selfies and some are not",
           len({r.note for r in rows}) == 2, str({r.note for r in rows}))

    sc = bd.score(labels, out / "analysis")
    expect("the validator accepts the generated set", sc.report is not None and not sc.report.errors,
           str(sorted(sc.report.codes)) if sc.report else "")
    expect("the scorer produces a number on it", sc.scored, sc.withheld_because)
    if not sc.scored:
        return
    n_correct = sum(sc.confusion[s][s] for s in SHAPES)
    # Every photo the scorer CLASSIFIED must be right. It is also allowed to decline: a body whose
    # deciding ratio falls inside its own error bar comes back `indeterminate` and is excluded
    # rather than guessed. Counting those as wrong would punish the refusal, and ignoring them
    # silently would hide it, so both are asserted here.
    declined = [r for r in sc.results if r.predicted == INDETERMINATE]
    check("accuracy on known truth, over the photos it classified", sc.accuracy, 1.0, tol=0.0)
    expect("and anything it declined is reported, not silently dropped",
           all(r.rule for r in declined), f"{len(declined)} declined")
    print(f"       {n_correct}/{len(sc.evidence)} photos, {sc.n_subjects} subjects, "
          f"{len(declined)} declined as indeterminate")
    off = [(r.label.photo, r.label.shape, r.predicted, r.rule) for r in sc.evidence if not r.ok]
    for photo, want, got, rule in off:
        print(f"  MISS  {Path(photo).name}: {want} -> {got}  ({rule})")
    expect("every class has real support",
           all(sc.per_class[s]["support"] >= bd.MIN_PHOTOS_PER_CLASS for s in SHAPES),
           str({s: sc.per_class[s]["support"] for s in SHAPES}))
    expect("no shape is predicted that was never labelled",
           all(sc.per_class[s]["predicted"] > 0 for s in SHAPES),
           str({s: sc.per_class[s]["predicted"] for s in SHAPES}))

    # the low-confidence rows (drawn on a taxonomy threshold) are kept out of the number
    guesses = [r for r in sc.results if r.label.confidence is not None
               and r.label.confidence < bd.LOW_CONFIDENCE]
    expect("the near-boundary rows are labelled as guesses", len(guesses) == 15, str(len(guesses)))
    expect("and are excluded from the accuracy",
           all(id(g) in {id(e) for e in sc.excluded} for g in guesses))
    expect("the excluded ones are still reported with their working",
           all(g.rule for g in sc.excluded))

    # an occluded photo must be reported as unmeasurable, never guessed into a class
    blind = [r for r in sc.results if not r.scored]
    expect("occluded photos come back undefined, not a wrong class", len(blind) > 0, str(len(blind)))
    # "says why" means a reason, not one particular wording: an occluded torso and a body row with
    # no photo behind it fail for different reasons and both have to name theirs.
    expect("and every one of them says why", all(r.rule for r in blind),
           str([r.rule for r in blind if not r.rule][:2]))
    occluded = [r for r in blind if "shoulder line" in r.rule or "hip line" in r.rule]
    unwired = [r for r in blind if "needs the photo" in r.rule]
    expect("an occluded torso says which line it could not read", len(occluded) > 0,
           str(len(occluded)))
    expect("a body row with no photo behind it says that instead of guessing",
           all(r.label.target == "body" for r in unwired) and len(unwired) > 0,
           str([r.label.target for r in unwired][:3]))

    # the same set, but the support bar raised above what the set can meet: the gate has to fire on
    # its own, not only because another check happened to fail
    strict = bd.score(labels, out / "analysis", min_photos=1000)
    expect("a support bar the set cannot meet withholds the number", not strict.scored)
    expect("with no accuracy attached", strict.accuracy is None and not strict.per_class)
    expect("and the reason is about support, not a crash",
           "usable evidence" in strict.withheld_because, strict.withheld_because)

    # a genuinely too-small subset: 4 subjects, 12 photos, every row perfectly well formed
    small = out / "small.jsonl"
    small.write_text("\n".join(lines[:12]) + "\n", encoding="utf-8")
    sc2 = bd.score(small, out / "analysis")
    expect("a 12-photo subset is refused, not scored", not sc2.scored, sc2.withheld_because)
    expect("with no accuracy attached", sc2.accuracy is None)
    expect("and the reason is the validator, not a crash",
           "validator" in sc2.withheld_because, sc2.withheld_because)


def healthy_rows(n_subjects: int = 2, n_photos: int = 4) -> list[bd.PhotoLabel]:
    """A set big and varied enough to pass every gate, so a finding about it is about that finding."""
    return [bd.parse_row({"photo": f"{shape}_{subj}_{k}.jpg", "subject": f"{shape}_{subj}",
                          "shape": shape, "confidence": 0.9}, i + 1)
            for shape in SHAPES for subj in range(n_subjects)
            for i, k in enumerate(range(n_photos))]


def test_target_is_load_bearing(tmp: Path) -> None:
    """The clothed form and the body are different measurements, and the label has to say which.

    A person in an A-line skirt is the case that matters: the silhouette where the hip should be IS
    the skirt, so measuring it as a body gives numbers no body has and `measure(target="body")`
    refuses it. If the scorer ignored a row's target, this test would see a skirt measured as a hip.
    """
    print("\na fit label is measured as a fit, and would be refused as a body")
    rng = np.random.default_rng(3)
    labels, pose = bd.render_person("hourglass", rng, skirt="flared")
    folder = tmp / "flare" / "analysis" / "hg_flare"
    bd.write_analysis(labels, pose, tmp / "flare", "hg_flare")

    as_fit, err_fit = bd.measure_photo(folder, target="fit")
    expect("the flared skirt measures as a fit form", as_fit is not None and as_fit["usable"],
           err_fit or "; ".join(as_fit.get("violations", [])))

    # A body measurement needs the photo, because the mask of a person comes from pixels
    # (Sapiens) and an analysis directory holds none. Asking without one must refuse loudly
    # rather than quietly measure the skirt with the clothes mask - that silent fallback is
    # the exact conflation the two targets exist to prevent.
    no_src, err_none = bd.measure_photo(folder, target="body")
    expect("a body measurement without the photo refuses instead of falling back",
           no_src is None and "needs the photo" in err_none, err_none or "it measured something")
    unreadable = tmp / "flare" / "does_not_exist.jpg"
    bad_src, err_bad = bd.measure_photo(folder, target="body", source=unreadable)
    expect("and it does not fall back to the clothes mask when the photo is unreadable",
           bad_src is None and "body mask failed" in err_bad, err_bad or "it measured something")

    # The anatomy gate itself is unchanged and still the backstop: hand it the clothes mask
    # directly and a flared skirt is not a body.
    from body_metrics import measure, silhouette_mask  # noqa: PLC0415
    as_body = measure(silhouette_mask(labels), pose, target="body")
    expect("the flared skirt is REFUSED as a body", as_body is not None and not as_body["usable"],
           "; ".join(as_body.get("violations", [])) or "it was accepted - fit and body have become "
           "interchangeable")
    expect("and it is refused for naming the target",
           any("for a body" in v for v in (as_body or {}).get("violations", [])),
           "; ".join((as_body or {}).get("violations", [])))

    fit_shape = body_shape(as_fit)["shape"]
    expect("the fit form of an hourglass in an A-line skirt does NOT read as hourglass",
           fit_shape != "hourglass", f"fit says {fit_shape}, body_shape({body_shape(as_fit)['rule']})")
    print("       body: hourglass, both ratios inside the hourglass band")
    print(f"       fit : {fit_shape}  - {body_shape(as_fit)['rule']}")

    # A label that claims the BODY while the photo only supports a fit reading is a CONFLICT, not a
    # silent correction in either direction: the scorer reports both and leaves it to a person.
    truth = "hourglass"
    row = bd.parse_row({"photo": "photos/hg_flare.png", "subject": "s1", "shape": truth,
                        "target": "fit", "confidence": 0.9}, 1)
    rep = bd.validate_labels([row], measured={"photos/hg_flare.png": (fit_shape, "the rule", "fit")})
    expect("label vs measurement disagreement is reported as a conflict",
           "label-measure-conflict" in codes(rep, "warning"), str(sorted(codes(rep))))
    f = next((f for f in rep.findings if f.code == "label-measure-conflict"), None)
    expect("the conflict carries both names", f is not None and truth in f.message
           and fit_shape in f.message, f.message if f else "")
    expect("and says neither side was silently preferred",
           f is not None and "NEITHER SIDE IS PREFERRED" in f.message, f.message if f else "")
    expect("and the fix tells a person which way to look",
           f is not None and "mask or the label is wrong" in f.action, f.action if f else "")

    # a single disagreement inside an otherwise healthy set is a warning, not a veto
    rows = healthy_rows()
    measured = {r.photo: (r.shape, "rule", r.target) for r in rows}
    measured[rows[0].photo] = ("pear", "shoulder/hip=0.61, waist/hip=0.42", "fit")
    rep = bd.validate_labels(rows, measured=measured)
    expect("one conflict in 40 photos is reported, not treated as a failure",
           "label-measure-conflict" in codes(rep, "warning")
           and "conflict-rate" not in codes(rep, "error"), str(sorted(codes(rep))))
    expect("and that set has no errors otherwise", not rep.errors, str(rep.codes))

    # systematic disagreement is a different matter
    measured = {r.photo: ("pear" if r.shape != "pear" else "apple", "rule", r.target) for r in rows}
    rep = bd.validate_labels(rows, measured=measured)
    expect("most photos disagreeing with their labels DOES invalidate the set",
           "conflict-rate" in codes(rep, "error"), str(sorted(codes(rep))))
    expect("and the set stops being scorable", not rep.scorable)

    # the same photo, labelled with what the fit form actually is, is not a conflict
    row = bd.parse_row({"photo": "photos/hg_flare.png", "subject": "s1", "shape": fit_shape,
                        "target": "fit", "confidence": 0.9}, 1)
    rep = bd.validate_labels([row], measured={"photos/hg_flare.png": (fit_shape, "the rule", "fit")})
    expect("a fit label that matches the fit form is not a conflict",
           "label-measure-conflict" not in codes(rep), str(sorted(codes(rep))))

    # and a TUCKED skirt is the honest limit of all this: nothing in the silhouette distinguishes it
    # from the body, which is why `target` is something a person states and the code never guesses
    labels2, pose2 = bd.render_person("hourglass", np.random.default_rng(5), skirt="tucked")
    folder2 = tmp / "flare" / "analysis" / "hg_tucked"
    bd.write_analysis(labels2, pose2, tmp / "flare", "hg_tucked")
    tucked_fit, _ = bd.measure_photo(folder2, target="fit")
    tucked_body = measure(silhouette_mask(labels2), pose2, target="body")
    expect("a tucked skirt is indistinguishable from the body by measurement alone",
           tucked_fit is not None and tucked_body is not None and tucked_body["usable"]
           and body_shape(tucked_fit)["shape"] == body_shape(tucked_body)["shape"],
           "so `target` stays an annotator's statement, not something the pipeline infers")
    expect("which is exactly why the body path refuses to reuse the clothes mask",
           bd.measure_photo(folder2, target="body")[0] is None,
           "a tucked skirt would sail through the anatomy gate, so the target has to be stated")


def test_scorer_needs_an_analysis_folder(tmp: Path) -> None:
    print("\nscoring without a measurement source measures nothing and says so")
    p = write_labels(tmp / "rows_only.jsonl", [
        {"photo": f"{s}_{i}.jpg", "subject": f"{s}_{i}", "shape": s, "confidence": 0.9}
        for s in SHAPES for i in range(4)])
    sc = bd.score(p, None)
    expect("no accuracy without an analysis folder", not sc.scored and sc.accuracy is None)
    expect("and the reason says nothing was measured",
           "measured at all" in sc.withheld_because, sc.withheld_because)
    expect("the validator admits it did not cross-check",
           "not-cross-checked" in codes(sc.report, "info"), str(sorted(codes(sc.report))))
    sc_missing = bd.score(p, tmp / "nowhere")
    expect("a missing analysis folder is not a crash", not sc_missing.scored)
    expect("every photo is reported as unmeasured, with a reason",
           len(sc_missing.results) == len(bd.load_labels(p)[0])
           and all(not r.scored and r.rule for r in sc_missing.results))


# ---------------------------------------------------------------- the real 12 photos

def twelve_photo_labels(confidence: float = 0.5) -> Path | None:
    """A label file for the 12 real photos, all one subject - the mistake this tool exists to catch.

    Built in a temp dir, never in outputs/: nothing the analysis already produced is touched, and the
    label file is a test fixture, not a claim about those photos. `confidence` is a parameter so a
    second run can label them confidently and show the refusal comes from the subject count alone.
    """
    if not REAL_ANALYSIS.is_dir():
        return None
    photos = sorted(p.parent.name for p in REAL_ANALYSIS.glob("*/report.json"))
    if len(photos) < 4:
        return None
    d = Path(tempfile.mkdtemp(prefix="body_dataset_real_"))
    rows = [{"photo": f"{name}.jpg", "subject": "the_only_person_in_these_photos", "shape": "pear",
             "target": "fit", "annotator": "this test", "confidence": confidence,
             "note": "labelled by the fit form, which is all a clothed photo can give"}
            for name in photos]
    return write_labels(d / "labels.jsonl", rows)


def test_refuses_the_real_twelve() -> None:
    """The actual case: 12 photos of one person, on the actual saved analyses.

    This is the run that matters. Every one of those rows is well-formed and in the taxonomy, and
    the measurement may well agree with the labels - and the answer must still be that there is no
    accuracy to report, because twelve photos of one person contain one body shape.
    """
    print("\nthe real 12 photos (outputs/train_analysis)")
    labels = twelve_photo_labels()
    if labels is None:
        print(f"  skipped: no analysis folder at {REAL_ANALYSIS}")
        return
    rows = bd.load_labels(labels)[0]
    print(f"  {len(rows)} rows, one subject, written to {labels.parent}")

    rep = bd.validate_file(labels, REAL_ANALYSIS)
    expect("every row is well formed", not rep.problems and not rep.rejects,
           f"{len(rep.rejects)} rejected: {[r.note for r in rep.rejects][:2]}")
    expect("no row is rejected as malformed", "row-rejected" not in codes(rep))
    agree = sum(1 for f in rep.findings if f.code == "label-measure-conflict")
    print(f"       and {agree} of them disagree with the measurement anyway")
    expect("the set is rejected", not rep.scorable, str(sorted(codes(rep))))
    expect("specifically for having one subject", "too-few-subjects" in codes(rep, "error"),
           str(sorted(codes(rep, "error"))))
    expect("and for having one class", "missing-classes" in codes(rep, "warning"),
           str(sorted(codes(rep, "warning"))))

    sc = bd.score(labels, REAL_ANALYSIS)
    expect("the scorer refuses to score it", not sc.scored, sc.withheld_because)
    expect("no accuracy number anywhere", sc.accuracy is None and not sc.per_class)
    expect("the refusal names the reason", "validator" in sc.withheld_because, sc.withheld_because)
    expect("every photo is still accounted for", sc.n_photos == len(rows), str(sc.n_photos))

    # The same 12 photos labelled CONFIDENTLY, to prove the refusal comes from having one subject
    # and not from the guess filter that the fixture above also trips.
    confident = twelve_photo_labels(confidence=0.95)
    sc2 = bd.score(confident, REAL_ANALYSIS)
    expect("still refused when every label is confident", not sc2.scored, sc2.withheld_because)
    expect("for the same reason", "too-few-subjects" in sc2.withheld_because, sc2.withheld_because)
    # Not an exact count: how many of the 12 real photos clear the anatomy gate moves whenever the
    # measurement is improved, and pinning it would fail on that rather than on a real fault. What
    # matters here is only that the refusal is NOT coming from the confidence filter.
    expect("and no row was rejected for want of confidence",
           sc2.report is not None and not sc2.report.rejects,
           f"{len(sc2.report.rejects) if sc2.report else '?'} rejected")
    expect("and every photo it did use was above the confidence bar",
           all(r.label.confidence is None or r.label.confidence >= bd.LOW_CONFIDENCE
               for r in sc2.evidence),
           f"{sc2.n_measurable} measurable of {sc2.n_photos}")

    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        rc = bd.main(["score", str(labels), "--analysis", str(REAL_ANALYSIS)])
    text = buf.getvalue()
    expect("the CLI prints NO ACCURACY REPORTED", "NO ACCURACY REPORTED" in text)
    expect("and exits non-zero so a pipeline cannot miss it", rc == 3, str(rc))
    expect("the printed report contains no accuracy figure", "accuracy:" not in text)

    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        rc = bd.main(["validate", str(labels), "--analysis", str(REAL_ANALYSIS)])
    expect("validate exits non-zero on a rejected set", rc == 1, str(rc))
    expect("and prints the fix", "different people" in buf.getvalue())


# ---------------------------------------------------------------- CLI on a good set

def test_cli_on_a_good_set(tmp: Path) -> None:
    print("\nCLI on a set that is good enough")
    out = tmp / "cli"
    labels = bd.generate(out, seed=11, subjects_per_shape=4)
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        rc = bd.main(["score", str(labels), "--analysis", str(out / "analysis")])
    text = buf.getvalue()
    expect("score exits 0 when it has a number", rc == 0, str(rc))
    expect("and prints a confusion matrix", "confusion matrix" in text)
    expect("with a row and a column per class",
           all(s in text for s in SHAPES) and "label \\ measured" in text)
    expect("and an accuracy", "accuracy:" in text)


def test_reproducibility(tmp: Path) -> None:
    """One person, measured one way, must come back one shape.

    This is the only check in the file that needs no correct labels to fail: it compares the
    pipeline against itself. The real case is the 12 photos of one person in outputs/train_analysis,
    where the Sapiens body mask returns hourglass x3, inverted triangle x2, pear x1 - agreement
    0.50, which is what stopped the body-shape work. Everything here is a pure unit test on a
    hand-written `measured` map, so each case is exactly the situation it claims to be.
    """
    print("\nthe same person must measure the same way every time")

    def rows_for(subject: str, target: str, n: int) -> list[bd.PhotoLabel]:
        return [bd.parse_row({"photo": f"{subject}_{i}.jpg", "subject": subject, "shape": "pear",
                              "target": target, "confidence": 0.9}, i + 1) for i in range(n)]

    def measured_for(subject: str, target: str, shapes: list[str]) -> dict:
        return {f"{subject}_{i}.jpg": (s, "the rule", target) for i, s in enumerate(shapes)}

    # the real case: one body, four different answers
    unstable = ["hourglass", "inverted triangle", "hourglass", "pear", "inverted triangle", "hourglass"]
    rep = bd.validate_labels(rows_for("S1", "body", 6), [], [], measured_for("S1", "body", unstable))
    expect("a body subject that changes shape is an ERROR, not a warning",
           "subject-inconsistent" in codes(rep, "error"), str(sorted(codes(rep))))
    f = next((x for x in rep.findings if x.code == "subject-inconsistent"), None)
    expect("it names every shape it returned", f is not None and all(
        s in f.message for s in ("hourglass", "inverted triangle", "pear")), f.message if f else "")
    expect("and gives the agreement rate", f is not None and "50%" in f.message,
           f.message if f else "")
    expect("and says this is measurement noise, not a labelling problem",
           f is not None and "not a labelling one" in f.action, f.action if f else "")
    expect("and points at the waist", f is not None and "waist" in f.action, f.action if f else "")

    # the same disagreement on a fit form is expected, not an error
    rep_fit = bd.validate_labels(rows_for("S1", "fit", 6), [], [],
                                 measured_for("S1", "fit", unstable))
    expect("a fit form that changes shape is NOT an error",
           "subject-inconsistent" not in codes(rep_fit, "error")
           and "subject-inconsistent" not in codes(rep_fit, "warning"),
           str(sorted(codes(rep_fit))))
    expect("but it is reported as context", "fit-form-varies" in codes(rep_fit, "info"),
           str(sorted(codes(rep_fit))))
    expect("and explained: the same person in a coat and a swimsuit really are two fit forms",
           any("expected rather than wrong" in x.message
               for x in rep_fit.findings if x.code == "fit-form-varies"))

    # a subject that reproduces must produce no finding at all
    stable = ["hourglass"] * 6
    rep_ok = bd.validate_labels(rows_for("S2", "body", 6), [], [], measured_for("S2", "body", stable))
    expect("a subject that reproduces raises nothing",
           "subject-inconsistent" not in codes(rep_ok), str(sorted(codes(rep_ok))))

    # too few photos to judge: two of six is not evidence of instability
    rep_thin = bd.validate_labels(rows_for("S3", "body", 2), [], [],
                                  measured_for("S3", "body", ["hourglass", "pear"]))
    expect("fewer than 3 photos is not held against a subject",
           "subject-inconsistent" not in codes(rep_thin), str(sorted(codes(rep_thin))))

    # photos that could not be measured say nothing either way
    mixed = measured_for("S4", "body", ["hourglass"] * 4)
    mixed["S4_5.jpg"] = (UNDEFINED, "no silhouette at the hip line", "body")
    mixed["S4_6.jpg"] = (UNDEFINED, "no silhouette at the hip line", "body")
    rep_mixed = bd.validate_labels(rows_for("S4", "body", 6), [], [], mixed)
    expect("unmeasurable photos are excluded from the judgement",
           "subject-inconsistent" not in codes(rep_mixed), str(sorted(codes(rep_mixed))))
    cons = bd.subject_consistency(rows_for("S4", "body", 6), mixed)
    expect("and they do not count towards the photos it needed",
           cons["groups"][("S4", "body")]["n"] == 4, str(cons["groups"][("S4", "body")]))

    # fit and body are never compared with each other, for the same person
    both = {**measured_for("S5", "fit", ["pear"] * 4), **measured_for("S5", "body", stable)}
    rows_both = rows_for("S5", "fit", 4)
    rows_both += [bd.parse_row({"photo": f"S5_b{i}.jpg", "subject": "S5", "shape": "pear",
                                "target": "body", "confidence": 0.9}, 10 + i) for i in range(4)]
    both.update({f"S5_b{i}.jpg": (s, "the rule", "body")
                 for i, s in enumerate(["hourglass"] * 4)})
    cons2 = bd.subject_consistency(rows_both, both)
    expect("a fit form and a body are judged as separate groups",
           set(cons2["groups"]) == {("S5", "fit"), ("S5", "body")}, str(sorted(cons2["groups"])))

    # and the scorer prints it, because a withheld score needs the reason. Driven through a
    # hand-built Score rather than bd.score(), because bd.score() measures for itself and these
    # rows have no analysis behind them - which would leave nothing to judge.
    shapes = ["hourglass", "inverted triangle", "hourglass", "pear",
              "inverted triangle", "hourglass"]
    results = [bd.RowResult(bd.parse_row({"photo": f"S1_{i}.jpg", "subject": "S1", "shape": "pear",
                                          "target": "body", "confidence": 0.9}, i + 1),
                           s, "the rule", None)
               for i, s in enumerate(shapes)]
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        bd.print_score(bd.Score(False, results, [], withheld_because="held back for this test"),
                       show_rows=False)
    printed = out.getvalue()
    expect("the scorer prints a reproducibility section", "reproducibility" in printed,
           printed[-200:])
    expect("and flags the instability", "UNSTABLE" in printed, printed[-300:])
    expect("and counts how many subjects disagree with themselves",
           "disagree with themselves" in printed, printed[-300:])

    # a subject that reproduces must be told so, not left silent
    steady = [bd.RowResult(bd.parse_row({"photo": f"S2_{i}.jpg", "subject": "S2", "shape": "pear",
                                         "target": "body", "confidence": 0.9}, i + 1),
                           "hourglass", "the rule", None) for i in range(6)]
    out2 = io.StringIO()
    with contextlib.redirect_stdout(out2):
        bd.print_score(bd.Score(False, steady, [], withheld_because="held back for this test"),
                       show_rows=False)
    expect("a subject that reproduces is reported as self-consistent",
           "self-consistent" in out2.getvalue(), out2.getvalue()[-300:])


def main() -> int:
    tmp = tmp_dir()
    try:
        test_taxonomy_matches_the_classifier()
        test_shape_calling_is_normalised()
        test_row_schema(tmp)
        test_cm_and_pixels_agree()
        test_set_level_traps(tmp)
        test_synthetic_set_scores_itself(tmp)
        test_target_is_load_bearing(tmp)
        test_reproducibility(tmp)
        test_scorer_needs_an_analysis_folder(tmp)
        test_refuses_the_real_twelve()
        test_cli_on_a_good_set(tmp)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
        for leftover in Path(tempfile.gettempdir()).glob("body_dataset_real_*"):
            shutil.rmtree(leftover, ignore_errors=True)

    print()
    if FAILS:
        print(f"FAILED {len(FAILS)}: " + ", ".join(FAILS))
        return 1
    print("all checks passed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
