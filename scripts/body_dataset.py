"""A label file for body shape, a validator that knows the traps, and a scorer that refuses to guess.

    venv/Scripts/python.exe scripts/body_dataset.py generate  <dir>
    venv/Scripts/python.exe scripts/body_dataset.py validate <labels.jsonl> --analysis <dir>
    venv/Scripts/python.exe scripts/body_dataset.py score    <labels.jsonl> --analysis <dir>

Why this module exists
----------------------
The 12 photos in `outputs/train_analysis` were believed to be a training set "with every body
shape" in it. They are 12 photos of ONE person, so they contain exactly one body shape and can
neither train nor validate a classifier. That failure passes every row-level check: each photo has
a valid label, every label is in the taxonomy, nothing is duplicated. It is only visible at the
level of the whole set - how many distinct SUBJECTS there are, how many photos per class, whether
the classes balance - which is why `validate_labels()` looks at the set and not just the rows, and
why a run that finds those traps withholds the score instead of printing a number.

Two more traps live here, both inherited from `body_metrics`:

  **A label's `target` decides what is being described.** "fit" is the clothed form - what a
  garment has to fit; on a person in an A-line skirt that measurement is the skirt. "body" is the
  person, and it needs a body mask, which the clothes parser cannot give: 9 of the 12 photos
  measure as a fit form and none of the 12 as a body. So every row records which one it means, the
  scorer measures with exactly that target, and mixing the two inside one file is reported rather
  than quietly averaged.

  **The taxonomy is a convention.** `body_shape()` names five shapes from two ratios, with the
  `waist/hip` and `shoulder/hip` thresholds drawn by eye. `hourglass` and `diamond` cannot be
  separated from one 2D photo at all, so `diamond` is not a class here and no path in this file
  invents a sixth. The scorer prints the `rule` string behind every disagreement, because near a
  boundary the label and the measurement are both defensible and the reader - not the scorer -
  should see the working.

The scorer is not allowed to report an accuracy it cannot stand behind. It withholds the number
when the validator rejects the set, when any class has too little support to give a rate at all,
or when too few photos survived measurement. Withholding is a first-class answer, not a failure:
`score()` returns a report whose `scored` is False and says why, and the CLI exits non-zero with
the reason printed.

Synthetic ground truth
----------------------
`generate()` builds bodies whose shoulder / waist / hip breadths are known exactly, in the same
label-map layout `analyze_person.py` writes, so the scorer reads them through exactly the code
path it uses for real photos. That is what makes the scorer testable at all: without ground truth
there is nothing to assert, and without real photos there is nothing to assert it on yet. It is
not a model of people - the shapes are the shapes the generator was told to draw - so it proves
the scorer is wired correctly, and nothing whatsoever about how well the taxonomy matches real
bodies.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
from body_metrics import (  # noqa: E402
    ANATOMY, body_shape, measure, measure_body, plausibility, pose_from_report, silhouette_mask,
)

# The five shapes `body_shape()` can return. `test_body_dataset.py` asserts this list against what
# that function actually emits, so the taxonomy here cannot drift away from it unnoticed.
SHAPES = ("hourglass", "pear", "apple", "rectangle", "inverted triangle")
UNDEFINED = "undefined"
# `body_shape()` returns this when a taxonomy boundary falls inside the measurement's own
# uncertainty interval - the waist is a flat stretch and the photo cannot resolve which side of
# 0.85 it is on. It is a refusal, not a class, so it is handled exactly like UNDEFINED: kept out
# of the confusion matrix and out of the reproducibility grouping. Letting it through would
# either KeyError the matrix or, worse, quietly report it as agreement.
INDETERMINATE = "indeterminate"
NO_SHAPE = (UNDEFINED, INDETERMINATE)

# Where `body_shape()` puts each shape, read off its own thresholds (a waist is defined at
# waist/hip <= 0.85; shoulders and hips are even for 0.90 < shoulder/hip < 1.05). The generator
# draws from these so a synthetic body is unambiguously one named shape, and `shape_from_cm()` reads
# the same regions to check optional recorded ground truth.
SHAPE_REGIONS = {
    "hourglass":         {"waist_over_hip": (0.62, 0.85), "shoulder_over_hip": (0.90, 1.05)},
    "pear":              {"waist_over_hip": (0.60, 0.85), "shoulder_over_hip": (0.70, 0.90)},
    "apple":             {"waist_over_hip": (0.85, 1.10), "shoulder_over_hip": (0.82, 0.95)},
    "rectangle":         {"waist_over_hip": (0.85, 1.10), "shoulder_over_hip": (0.95, 1.15)},
    "inverted triangle": {"waist_over_hip": (0.60, 0.85), "shoulder_over_hip": (1.05, 1.25)},
}
# How far inside a region a synthetic body is drawn. The measurement reads breadths off a raster
# along a sampled line, so a ratio carries ~1-2% of quantisation error; drawing this far from a
# threshold means a failure on a synthetic body is a failure in the code and not a coin toss
# against the taxonomy. Bodies meant to sit ON a boundary are the deliberate exception.
MEASUREMENT_MARGIN = 0.04
ANATOMY_MARGIN = 0.03    # a synthetic body also keeps clear of the ANATOMY bounds, not just the taxonomy
NEAR_BOUNDARY = 0.015    # a body this close to a threshold is a judgement call, not a fact
LOW_CONFIDENCE = 0.6     # below this the label is a guess, and must not be counted as evidence

REQUIRED = ("photo", "subject", "shape")
OPTIONAL = ("target", "annotator", "confidence", "note", "analysis")
CM_KEYS = ("shoulder_cm", "waist_cm", "hip_cm")
# Written as a comment on the first line of a generated file, and free to repeat: `load_labels`
# skips `#` lines, so the format is recorded in the file without costing a parse.
FORMAT = "body_shape_labels/v1"

# Minimums for a score. These are honesty thresholds, not statistical targets: a confusion matrix
# over 12 photos of one person is a table, not a measurement, and printing an accuracy beside it
# invites the reader to treat it as one.
MIN_SUBJECTS = 5             # below this the set cannot show generalisation at all
MIN_SUBJECTS_PER_CLASS = 2   # one person per class is an anecdote
MIN_PHOTOS_PER_CLASS = 3     # precision on support 1 is a coin toss with extra steps
MIN_SCORE_PHOTOS = 12        # fewer than this and the whole accuracy moves by a whole photo
MAX_CONFLICT_RATE = 0.20     # above this, label-vs-measurement disagreement invalidates the set
MIN_PHOTOS_PER_SUBJECT = 3   # below this a subject cannot be held to a stable label
MIN_SUBJECT_AGREEMENT = 0.80  # the modal shape must hold this much of one subject's photos


# ============================================================ label rows

@dataclass
class PhotoLabel:
    """One labelled photo. `line` is the 1-based line it came from, for error messages."""

    line: int
    photo: str
    subject: str
    shape: str
    target: str = "fit"
    confidence: float | None = None
    annotator: str | None = None
    note: str | None = None
    analysis: str | None = None
    cm: dict[str, float] | None = None
    extra: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        d: dict = {"photo": self.photo, "subject": self.subject, "shape": self.shape,
                   "target": self.target}
        if self.cm is not None:
            d["measurements"] = dict(self.cm)
        if self.confidence is not None:
            d["confidence"] = self.confidence
        if self.annotator is not None:
            d["annotator"] = self.annotator
        if self.note is not None:
            d["note"] = self.note
        if self.analysis is not None:
            d["analysis"] = self.analysis
        d.update(self.extra)
        return d


def normalise_shape(value: object) -> str | None:
    """Fold the spellings a person actually types onto a taxonomy name, or None if it is not one.

    Only case, underscores and hyphens are folded, plus two unambiguous synonyms. Anything vaguer
    ("slim", "curvy", "plus size") is left to be rejected: mapping one of those onto a shape would
    make a decision the taxonomy never made, and the resulting label would be unfalsifiable.
    """
    if not isinstance(value, str):
        return None
    key = " ".join(value.strip().lower().replace("_", " ").replace("-", " ").split())
    if key in SHAPES:
        return key
    return {"triangle": "inverted triangle", "inverted": "inverted triangle",
            "hour glass": "hourglass", "rect": "rectangle"}.get(key)


def parse_row(obj: object, line: int) -> PhotoLabel:
    """Turn a decoded JSON object into a PhotoLabel, or raise ValueError with a usable message.

    Unknown keys are kept in `extra` rather than dropped: an unrecognised field usually means the
    labeller wrote something this validator has never heard of, and losing it would hide that.
    """
    if not isinstance(obj, dict):
        raise ValueError(f"row must be a JSON object, got {type(obj).__name__}")
    missing = [k for k in REQUIRED if not obj.get(k)]
    if missing:
        raise ValueError(f"missing required field(s): {', '.join(missing)}"
                         + f" (every row needs {', '.join(REQUIRED)})")
    shape = normalise_shape(obj["shape"])
    if shape is None:
        raise ValueError(
            f"shape {obj['shape']!r} is not one of {', '.join(SHAPES)}."
            + (" 'diamond' is deliberately not a class: it cannot be told from 'hourglass' in one "
               "2D photo" if str(obj["shape"]).strip().lower() in ("diamond", "inverted diamond")
               else ""))

    target = obj.get("target", "fit")
    if target not in ("fit", "body"):
        raise ValueError(f"target must be 'fit' or 'body', got {target!r} - a label has to say "
                         "whether it describes the person or the outfit they are wearing")

    cm = obj.get("measurements")
    if cm is not None:
        if not isinstance(cm, dict):
            raise ValueError("measurements must be an object of breadths in cm")
        absent = [k for k in CM_KEYS if k not in cm]
        if absent:
            raise ValueError(f"measurements needs all of {'/'.join(CM_KEYS)}; missing "
                             f"{', '.join(absent)} (a partial set cannot be checked)")
        try:
            cm = {k: float(cm[k]) for k in CM_KEYS}
        except (TypeError, ValueError) as e:
            raise ValueError(f"measurements must be numbers: {e}") from None
        bad = [f"{k}={cm[k]:g}" for k in CM_KEYS if not (10.0 <= cm[k] <= 120.0)]
        if bad:
            raise ValueError(f"implausible breadth(s) {', '.join(bad)} cm for an adult "
                             "(breadths, not circumferences; expect 10-120)")

    conf = obj.get("confidence")
    if conf is not None and (not isinstance(conf, (int, float)) or not 0.0 <= float(conf) <= 1.0):
        raise ValueError(f"confidence must be a number in 0..1, got {conf!r}")

    known = set(REQUIRED) | set(OPTIONAL) | {"measurements"}
    return PhotoLabel(
        line=line, photo=str(obj["photo"]), subject=str(obj["subject"]), shape=shape, target=target,
        confidence=None if conf is None else float(conf), annotator=obj.get("annotator"),
        note=obj.get("note"), analysis=obj.get("analysis"), cm=cm,
        extra={k: v for k, v in obj.items() if k not in known})


def load_labels(path: str | Path) -> tuple[list[PhotoLabel], list[PhotoLabel], list[str]]:
    """Read a JSONL label file into PhotoLabels, plus the rows that would not parse and why.

    Bad rows are COLLECTED rather than raised on: a labelling session interrupted halfway should
    still be usable for the photos that were finished, and one malformed line should not cost the
    whole set. Returns (rows, rejects, problems), where `problems` are file-level failures that
    leave nothing usable at all.
    """
    path = Path(path)
    if not path.exists():
        return [], [], [f"no label file at {path}"]
    rows: list[PhotoLabel] = []
    rejects: list[PhotoLabel] = []
    for n, text in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        text = text.strip()
        if not text or text.startswith("#"):
            continue                      # blank and '#' lines are free, for hand-written files
        try:
            obj = json.loads(text)
        except json.JSONDecodeError as e:
            rejects.append(PhotoLabel(n, "<unparsable line>", "?", "?", note=f"invalid JSON: {e}"))
            continue
        try:
            rows.append(parse_row(obj, n))
        except ValueError as e:
            src = obj if isinstance(obj, dict) else {}
            rejects.append(PhotoLabel(
                n, str(src.get("photo", "<no photo>")), str(src.get("subject", "?")),
                str(src.get("shape", "?")), note=str(e)))
    problems: list[str] = [] if rows or rejects else [f"{path} has no label rows in it"]
    return rows, rejects, problems


# ============================================================ validation

@dataclass
class Finding:
    """One thing wrong with the dataset, how bad it is, and what to do about it."""

    severity: str            # "error" blocks scoring, "warning" does not, "info" is context
    code: str
    message: str
    action: str
    rows: list[int] = field(default_factory=list)


@dataclass
class Report:
    """The result of validating a label file. `scorable` is False if any error was found."""

    rows: list[PhotoLabel] = field(default_factory=list)
    rejects: list[PhotoLabel] = field(default_factory=list)
    problems: list[str] = field(default_factory=list)
    findings: list[Finding] = field(default_factory=list)

    @property
    def errors(self) -> list[Finding]:
        return [f for f in self.findings if f.severity == "error"]

    @property
    def warnings(self) -> list[Finding]:
        return [f for f in self.findings if f.severity == "warning"]

    @property
    def scorable(self) -> bool:
        return not (self.errors or self.problems or self.rejects)

    def add(self, severity: str, code: str, message: str, action: str,
            rows: list[int] | None = None) -> None:
        self.findings.append(Finding(severity, code, message, action, rows or []))

    @property
    def codes(self) -> list[str]:
        return sorted({f.code for f in self.errors})

    def text(self, max_rows: int = 10) -> str:
        """Human-readable report, worst first, each finding carrying its own fix.

        A validator that says only "invalid" makes the caller guess, and a guess about a label file
        is how a set like the 12 photos gets mistaken for a dataset.
        """
        order = {"error": 0, "warning": 1, "info": 2}
        out = [f"{len(self.rows)} label row(s), {len(self.rejects)} rejected, "
               f"{len(self.errors)} error(s), {len(self.warnings)} warning(s)"]
        for p in self.problems:
            out.append(f"[ERROR] {p}")
        for r in self.rejects:
            out.append(f"[ERROR] row-rejected  line {r.line}: {r.note}")
            out.append("  fix:  correct that line, or prefix it with '#' until it can be redone")
        for f in sorted(self.findings, key=lambda x: (order.get(x.severity, 3), x.code)):
            out.append(f"[{f.severity.upper()}] {f.code}")
            out.append(f"  {f.message}")
            if f.rows:
                shown = ", ".join(str(r) for r in f.rows[:max_rows])
                out.append(f"  rows: {shown}{f' ... +{len(f.rows) - max_rows} more' if len(f.rows) > max_rows else ''}")
            out.append(f"  fix:  {f.action}")
            out.append("")
        return "\n".join(out).rstrip() + "\n"


def shape_from_cm(cm: dict[str, float]) -> dict:
    """Classify from recorded centimetre ground truth, so the label can be checked without a photo.

    The same two ratios decide it as in `body_shape()`, because the taxonomy is a convention about
    proportions rather than about pixels. Kept separate rather than faking a pixel measurement: a
    cm figure entered from a tape measure is independent evidence about the person, which is the
    only kind of evidence in this repo that could ever contradict the photo.
    """
    wh, sh = cm["waist_cm"] / cm["hip_cm"], cm["shoulder_cm"] / cm["hip_cm"]
    rule = f"waist/hip={wh:.2f}, shoulder/hip={sh:.2f} (from recorded cm)"
    if wh > 0.85:
        return {"shape": "apple" if sh < 0.95 else "rectangle", "rule": rule}
    if sh >= 1.05:
        return {"shape": "inverted triangle", "rule": rule}
    if sh <= 0.90:
        return {"shape": "pear", "rule": rule}
    return {"shape": "hourglass", "rule": rule}


def validate_labels(rows: list[PhotoLabel], rejects: list[PhotoLabel] | None = None,
                    problems: list[str] | None = None, measured: dict | None = None) -> Report:
    """Check label rows against the taxonomy AND against the set as a whole.

    Row-level: taxonomy, duplicate photos, cm sanity, one shape per subject. Set-level: distinct
    subjects, photos per class, class balance, and label-vs-measurement agreement. The set-level
    checks are the ones that catch "12 photos of one person", which is the whole reason this
    function looks at the set rather than at each row on its own.

    `measured` optionally maps photo path -> (shape, rule, target) from `body_shape()`, which lets
    the caller cross-check labels against what the photos actually measure. Doing it here rather
    than only in the scorer means the check happens before any number can be printed.
    """
    rep = Report(rows=list(rows), rejects=list(rejects or []), problems=list(problems or []))

    # ---- duplicate photos: one photo, one label
    seen: dict[str, PhotoLabel] = {}
    for r in rows:
        first = seen.get(r.photo)
        if first is None:
            seen[r.photo] = r
            continue
        agree = first.shape == r.shape and first.target == r.target
        rep.add("error", "duplicate-photo",
                f"{r.photo} is labelled on lines {first.line} and {r.line}"
                + ("" if agree else f" - '{first.shape}' then '{r.shape}'")
                + ("" if first.subject == r.subject
                   else f" (subjects '{first.subject}' and '{r.subject}')"),
                "keep exactly one row per photo. A photo of two people has no single body shape, "
                "so that is a mistake either way", [first.line, r.line])

    # ---- one subject, one shape: the property the subject field exists to express
    by_subject: dict[str, list[PhotoLabel]] = defaultdict(list)
    for r in rows:
        by_subject[r.subject].append(r)
    for subj, rs in sorted(by_subject.items()):
        shapes = {r.shape for r in rs}
        if len(shapes) > 1:
            rep.add("error", "subject-shape-conflict",
                    f"subject '{subj}' is given {len(shapes)} body shapes: "
                    f"{', '.join(sorted(shapes))}",
                    "a person's body shape does not change between their photos, so either a label "
                    "is wrong or two different people share a subject id",
                    [r.line for r in rs])
        targets = {r.target for r in rs}
        if len(targets) > 1:
            rep.add("warning", "subject-target-conflict",
                    f"subject '{subj}' has rows describing both {', '.join(sorted(targets))}",
                    "decide whether this person is being described or their outfit, and use one "
                    "target for the subject", [r.line for r in rs])

    # ---- optional cm ground truth must not contradict the label
    for r in rows:
        if not r.cm:
            continue
        got = shape_from_cm(r.cm)
        if got["shape"] != r.shape:
            rep.add("warning", "cm-label-conflict",
                    f"{r.photo} is labelled {r.shape} but its recorded cm breadths say "
                    f"{got['shape']} - {got['rule']}",
                    "the label and the tape measure cannot both be right, and neither is derived "
                    "from the other. Decide which one is describing the person", [r.line])

    # ---- the set as a whole
    n_subjects, n = len(by_subject), len(rows)
    # A plain dict, not a defaultdict: indexing one with a key that should not exist then raises
    # instead of quietly inventing an empty class, which is the kind of mistake that quietly
    # changes an imbalance warning into a crash or a crash into a wrong count.
    class_rows: dict[str, list[PhotoLabel]] = {}
    for r in rows:
        class_rows.setdefault(r.shape, []).append(r)

    if n_subjects < MIN_SUBJECTS:
        widest = max((len(v) for v in by_subject.values()), default=0)
        rep.add("error", "too-few-subjects",
                f"{n_subjects} distinct subject(s) across {n} photo(s), covering "
                f"{len(class_rows)} shape label(s). Row-level checks pass on this and it is still "
                f"not a dataset: {widest} photos of one person is one shape seen {widest} times, "
                f"and no classifier can be trained or validated on it",
                f"label at least {MIN_SUBJECTS} different people, several of each shape. Subject "
                f"is what makes photos independent data; without it this measures one body "
                f"{widest} times")
    elif n_subjects < 2 * MIN_SUBJECTS:
        rep.add("warning", "few-subjects",
                f"{n_subjects} distinct subjects across {n} photos: enough to smoke-test, not "
                f"enough to claim anything generalises",
                f"aim for at least {MIN_SUBJECTS} people per class, and quote the subject count "
                f"next to any accuracy")

    thin = {k: len(v) for k, v in sorted(class_rows.items()) if len(v) < MIN_PHOTOS_PER_CLASS}
    if thin:
        rep.add("error", "thin-classes",
                "class(es) with too few photos to give a precision and recall: "
                + ", ".join(f"{k}={v}" for k, v in thin.items()),
                f"every class needs at least {MIN_PHOTOS_PER_CLASS} photos, from "
                f"{MIN_SUBJECTS_PER_CLASS} different people, before a rate means anything",
                [r.line for k in thin for r in class_rows[k]])

    absent = [s for s in SHAPES if s not in class_rows]
    if absent and n:
        rep.add("warning", "missing-classes",
                f"the taxonomy has {len(SHAPES)} shapes and this set labels none of: "
                f"{', '.join(absent)}",
                "either the photos do not cover the taxonomy - in which case scope the task to the "
                "classes present and say so - or those photos are simply unlabelled")

    solo = [k for k, v in class_rows.items()
            if len({r.subject for r in v}) < MIN_SUBJECTS_PER_CLASS]
    if solo:
        rep.add("warning", "one-person-per-class",
                "class(es) where every photo is the same person: "
                + ", ".join(f"{k} ({', '.join(sorted({r.subject for r in class_rows[k]}))})"
                            for k in solo),
                f"a class needs at least {MIN_SUBJECTS_PER_CLASS} distinct people, or it is one "
                f"person's shape rather than a shape")

    counts = sorted((len(v) for v in class_rows.values()), reverse=True)
    if len(counts) >= 2 and counts[0] > 3 * counts[-1]:
        rep.add("warning", "class-imbalance",
                f"the largest class has {counts[0]} photos and the smallest {counts[-1]} "
                f"({counts[0] / counts[-1]:.0f}:1)",
                "anything trained on this will learn the majority class. Balance the classes, or "
                "report per-class recall only and never a single accuracy")

    for r in rows:
        if r.confidence is not None and r.confidence < LOW_CONFIDENCE:
            rep.add("info", "low-confidence",
                    f"{r.photo} is labelled {r.shape} at confidence {r.confidence:.2f}",
                    "keep it, but exclude it from any headline number", [r.line])

    # ---- does the label agree with what the photo measures?
    if measured is None:
        rep.add("info", "not-cross-checked",
                "labels were NOT checked against measurements (no analysis folder given)",
                "pass --analysis to have every photo measured and compared with its label. Until "
                "then a conflict between a label and the photo cannot be ruled out")
    else:
        conflicts: list[PhotoLabel] = []
        unmeasurable: list[PhotoLabel] = []
        for r in rows:
            got = measured.get(r.photo)
            if got is None:
                continue
            shape, rule = got[0], got[1]
            if shape == INDETERMINATE:
                unmeasurable.append(r)
                rep.add("warning", "indeterminate",
                        f"{r.photo} (labelled {r.shape}) cannot be resolved: {rule}",
                        "this is the measurement declining to pick a class, not a wrong answer. The "
                        "deciding ratio sits inside its own error bar, so the photo is too close to a "
                        "taxonomy boundary to score. It is not a conflict with the label and must not "
                        "be counted as one - move to a photo where the feature is clearer, or accept "
                        "that this body is near a boundary", [r.line])
            elif shape == UNDEFINED:
                unmeasurable.append(r)
                rep.add("warning", "unmeasurable",
                        f"{r.photo} (labelled {r.shape}) does not measure: {rule}",
                        "check the mask holds the body and the arms are excluded, or drop the "
                        "photo. A photo that cannot be measured is not evidence for any class",
                        [r.line])
            elif shape != r.shape:
                conflicts.append(r)
                rep.add("warning", "label-measure-conflict",
                        f"{r.photo} is labelled {r.shape} and measures as {shape}"
                        f" [{r.target} target] - {rule}. Both cannot be right, this set has no "
                        f"ground truth to settle it, and NEITHER SIDE IS PREFERRED",
                        "read the rule: if the measurement sits near a threshold (waist/hip 0.85, "
                        "shoulder/hip 0.90/1.05) the label may be a fair call, otherwise look at "
                        "whether the mask or the label is wrong, and correct that one", [r.line])
        if conflicts:
            rate = len(conflicts) / max(1, len(measured))
            rep.add("error" if rate > MAX_CONFLICT_RATE else "warning", "conflict-rate",
                    f"{len(conflicts)} of {len(measured)} labelled photo(s) "
                    f"({rate:.0%}) disagree with their label"
                    + ("" if rate > MAX_CONFLICT_RATE else f", under the {MAX_CONFLICT_RATE:.0%} "
                       "that would invalidate the set"),
                    "resolve the conflicts by hand, or fix whichever side is wrong, before "
                    "trusting a number from this set. The scorer refuses to average them away",
                    [r.line for r in conflicts])
        if unmeasurable:
            rep.add("info", "unmeasurable-count",
                    f"{len(unmeasurable)} photo(s) could not be measured at all and will be "
                    f"excluded from the accuracy rather than counted as wrong",
                    "those rows contribute nothing either way", [r.line for r in unmeasurable])
    # Runs last and needs no labels of its own to be correct: it compares the pipeline against
    # itself, so it still works on a set whose labels are all wrong in the same way.
    _report_consistency(rep, rows, measured)
    return rep


def subject_consistency(rows: list[PhotoLabel], measured: dict | None = None) -> dict:
    """Does the pipeline give one person the same shape every time?

    A body shape is a property of the person, not of the photo. So if the same subject,
    measured the same way, comes back as two different shapes, then either the measurement
    is noisy or the labels are wrong - and an accuracy computed over people is meaningless
    while that is true. This is the only check here that needs no correct labels to fail:
    it compares the pipeline against itself.

    Measured on the 12 photos in `outputs/train_analysis`, which are all one person: the
    Sapiens body mask returns 4 different shapes across the 6 photos it can measure
    (hourglass x3, inverted triangle x2, pear x1), so agreement is 0.50. That is the
    signal that stopped the body-shape work - not that the numbers were impossible, which
    the anatomy gate already catches, but that they were not reproducible.

    Photos are grouped by (subject, target). `fit` and `body` are never compared: a fit form
    legitimately changes with the outfit, so a person in a coat and the same person in a
    swimsuit are two different fit forms and one body.

    Returns a summary dict; `groups` maps (subject, target) to its label counts.
    """
    counts: dict[tuple[str, str], dict[str, int]] = {}
    for r in rows:
        if measured is None:
            continue
        got = measured.get(r.photo)
        if got is None or got[0] in NO_SHAPE:
            continue                                # a photo that was not classified says nothing
        key = (r.subject, r.target or "fit")
        counts.setdefault(key, {})
        counts[key][got[0]] = counts[key].get(got[0], 0) + 1

    groups, judged, unstable = {}, 0, []
    for (subject, target), tally in sorted(counts.items()):
        n = sum(tally.values())
        modal = max(tally, key=lambda k: (tally[k], k))
        agreement = tally[modal] / n
        groups[(subject, target)] = {"n": n, "modal": modal, "agreement": agreement,
                                     "shapes": dict(sorted(tally.items(), key=lambda kv: -kv[1]))}
        if n >= MIN_PHOTOS_PER_SUBJECT:
            judged += 1
            if len(tally) > 1:
                unstable.append({"subject": subject, "target": target, "n": n, "modal": modal,
                                 "agreement": agreement, "shapes": groups[(subject, target)]["shapes"],
                                 "line": next(r.line for r in rows if r.subject == subject)})
    unstable.sort(key=lambda u: u["agreement"])
    return {"groups": groups, "judged": judged, "unstable": unstable,
            "mean_agreement": (sum(u["n"] * u["agreement"] for u in unstable) /
                               max(1, sum(u["n"] for u in unstable))) if unstable else None}


def _report_consistency(rep: Report, rows: list[PhotoLabel], measured: dict | None) -> dict:
    """Add the intra-subject consistency findings. Returns the summary so the scorer can print it."""
    cons = subject_consistency(rows, measured)
    if measured is None or not cons["groups"]:
        return cons
    judged = cons["judged"]
    if judged == 0:
        return cons

    body_bad = [u for u in cons["unstable"] if u["target"] == "body"]
    fit_bad = [u for u in cons["unstable"] if u["target"] != "body"]

    if body_bad:
        worst = body_bad[0]
        detail = "; ".join(
            f"{u['subject']} -> {', '.join(f'{k} x{v}' for k, v in u['shapes'].items())} "
            f"(modal {u['modal']}, agreement {u['agreement']:.0%})" for u in body_bad[:4])
        severe = [u for u in body_bad if u["agreement"] < MIN_SUBJECT_AGREEMENT]
        rep.add("error" if severe else "warning", "subject-inconsistent",
                f"{len(body_bad)} of {judged} subject(s) measured as a body came back as more than "
                f"one shape: {detail}. A body shape is a property of the person, so the pipeline "
                f"disagreeing with itself about one person means an accuracy over people is not "
                f"measurable yet",
                "this is a measurement problem, not a labelling one - no relabelling fixes it. The "
                "waist is the measurement that moves: it is the narrowest row in a band, so a hip's "
                "rotation or a hand on the waist moves it. Widen the band, or take the waist from a "
                "landmark rather than from a minimum, and re-measure before trusting any accuracy",
                [u["line"] for u in body_bad])
    if fit_bad:
        rep.add("info", "fit-form-varies",
                f"{len(fit_bad)} subject(s) measured as more than one fit form: "
                + "; ".join(f"{u['subject']} -> {', '.join(u['shapes'])}" for u in fit_bad[:4])
                + ". This is expected rather than wrong - a fit form is the clothed shape, and the "
                  "same person in a coat and in a swimsuit really are two different fit forms. It is "
                  "reported so it is not mistaken for body-shape disagreement",
                "if these should agree, the photos are not comparable (different garments). If they "
                "need not, this is fine and the subject is simply not a body-shape sample",
                [u["line"] for u in fit_bad])
    return cons


def validate_file(path: str | Path, analysis: str | Path | None = None) -> Report:
    """Validate a label file, cross-checking against saved analyses when a folder is given.

    The analysis folder is the output of `analyze_person.py --out <dir>`: one folder per photo
    holding report.json, labels.png and masks/. Each row's `photo` is matched to a folder by stem
    (photo.jpg -> <dir>/photo/). A row that says target="body" is measured as a body, so a clothed
    mask comes back unmeasurable - which is the correct answer and not a failure.
    """
    rows, rejects, problems = load_labels(path)
    measured = None
    if analysis is not None:
        measured = {r.photo: classify_photo(analysis_dir_for(r, analysis), target=r.target,
                                           source=r.photo if Path(r.photo).exists() else None)[:2]
                    for r in rows}
    return validate_labels(rows, rejects, problems, measured)


# ============================================================ measuring

def measure_photo(analysis_dir: str | Path, target: str = "fit",
                  source: str | Path | None = None) -> tuple[dict | None, str]:
    """Measure one saved analysis exactly as the pipeline would, and return
    (measurement, error message). Never raises - a photo that cannot be read is a normal outcome
    the caller has to report, not a crash.

    target="fit" measures `labels.png` through `silhouette_mask`, with the pose rebuilt from
    report.json by `pose_from_report`.

    target="body" needs a mask of the person, which the clothes parser cannot give, so it goes
    through `body_metrics.measure_body` and needs `source` - the actual photo, because Sapiens
    runs on pixels and an analysis directory has none. Without `source` this refuses rather than
    falling back to the clothes mask: measuring a body with a clothes mask is the exact
    conflation the two targets exist to prevent, and it would return a confidently wrong
    "undefined" that looks like an unmeasurable photo instead of a wiring mistake.
    """
    d = Path(analysis_dir)
    report_path, labels_path = d / "report.json", d / "labels.png"
    if not report_path.exists() or not labels_path.exists():
        return None, f"no saved analysis at {d} (need report.json and labels.png)"
    try:
        report = json.loads(report_path.read_text(encoding="utf-8"))
        pose = pose_from_report(report)
    except (OSError, ValueError, KeyError) as e:
        return None, f"could not read {d}: {e}"
    if pose is None:
        return None, f"{d}: no usable pose (shoulders or hips not visible)"

    if target == "body":
        if source is None:
            return None, (f"{d}: a body measurement needs the photo itself, not just its analysis. "
                          f"Sapiens runs on pixels and this directory has none - pass the photo path")
        try:
            return measure_body(source, pose, target="body"), ""
        except Exception as e:                                  # noqa: BLE001 - reported, not raised
            return None, f"{d}: body mask failed: {e}"

    labels = np.asarray(Image.open(labels_path))
    hands_path = d / "masks" / "hands.png"
    hands = np.asarray(Image.open(hands_path)) > 127 if hands_path.exists() else None
    return measure(silhouette_mask(labels, hands), pose, target=target), ""


def classify_photo(analysis_dir: str | Path, target: str = "fit",
                   source: str | Path | None = None) -> tuple[str, str, dict | None]:
    """(shape, rule, measurement) for one saved analysis, or (undefined, reason, None).

    `body_shape()` returns undefined rather than a guess when the measurement does not stand up,
    which is what keeps an unmeasurable photo out of the confusion matrix instead of quietly
    landing it in some class. `source` is only needed for target="body" - see `measure_photo`.
    """
    m, err = measure_photo(analysis_dir, target=target, source=source)
    if m is None:
        return UNDEFINED, err, None
    shp = body_shape(m)
    return shp["shape"], shp["rule"], m


def analysis_dir_for(row: PhotoLabel, analysis: str | Path) -> Path:
    """Where a row's saved analysis lives: its own `analysis` field if given, else the photo's stem
    under the analysis root, which is how `analyze_person.py --out <dir>` lays things out."""
    return Path(row.analysis) if row.analysis else Path(analysis) / Path(row.photo).stem


# ============================================================ scoring

@dataclass
class RowResult:
    """What one photo scored, kept whole so every number in the report traces back to a photo."""

    label: PhotoLabel
    predicted: str
    rule: str
    measured: dict | None = None

    @property
    def ok(self) -> bool:
        return self.predicted == self.label.shape

    @property
    def scored(self) -> bool:
        return self.predicted not in NO_SHAPE


@dataclass
class Score:
    """The score, or the reason there is not one. `scored` False means every rate is None: the
    scorer would rather return nothing than a number that reads as a result."""

    scored: bool
    results: list[RowResult] = field(default_factory=list)      # everything that was measured
    evidence: list[RowResult] = field(default_factory=list)     # what the accuracy was computed on
    accuracy: float | None = None
    per_class: dict = field(default_factory=dict)
    confusion: dict = field(default_factory=dict)
    withheld_because: str = ""
    report: Report | None = None
    n_subjects: int = 0

    @property
    def n_photos(self) -> int:
        return len(self.results)

    @property
    def n_measurable(self) -> int:
        return sum(1 for r in self.results if r.scored)

    @property
    def excluded(self) -> list[RowResult]:
        """Rows kept out of the number: the photo could not be measured, or its own annotator
        recorded a label as a guess."""
        keep = {id(r) for r in self.evidence}
        return [r for r in self.results if id(r) not in keep]


def score(labels_path: str | Path, analysis: str | Path | None = None,
           min_photos: int = MIN_SCORE_PHOTOS) -> Score:
    """Score a label file against saved analyses, or explain why it cannot be scored.

    The gates run most-fundamental first. The label file is validated before any rate exists, and a
    validation error blocks the score outright: if the set has one subject or two photos of a class,
    no measurement of it is evidence of anything, however well the measurement happens to agree
    with the labels. Agreement is not validity - that is exactly why "12 photos of one person"
    survives a naive check.

    Rows whose annotator recorded a low confidence are kept out of the number. A label the person
    writing it called a guess must not be counted as evidence either way, and near a taxonomy
    threshold those rows are where the flips happen, so leaving them in would mostly measure the
    boundary convention rather than the scorer. They are still printed, marked `guess`.
    """
    rows, rejects, problems = load_labels(labels_path)
    if analysis is None:
        rep = validate_labels(rows, rejects, problems, None)
        return Score(False, [], withheld_because=(
            "no analysis folder given. Scoring needs the per-photo masks and poses that "
            "analyze_person.py writes, so nothing here has been measured at all"), report=rep)
    if not rows:
        rep = validate_labels(rows, rejects, problems, None)
        return Score(False, [], withheld_because="the label file has no usable rows", report=rep)

    # Measure once, with the target each row's own label declares. A row that says "body" and gets
    # a clothed silhouette comes back undefined, which is the correct answer and not a bug.
    results: list[RowResult] = []
    measured: dict = {}
    for r in rows:
        shape, rule, m = classify_photo(analysis_dir_for(r, analysis), target=r.target,
                                        source=r.photo if Path(r.photo).exists() else None)
        measured[r.photo] = (shape, rule, r.target)
        results.append(RowResult(r, shape, rule, m))

    rep = validate_labels(rows, rejects, problems, measured)
    evidence = [r for r in results if r.scored and
                (r.label.confidence is None or r.label.confidence >= LOW_CONFIDENCE)]
    n_subjects = len({r.label.subject for r in evidence})

    def refuse(why: str) -> Score:
        return Score(False, results, evidence, report=rep, n_subjects=n_subjects,
                     withheld_because=why)

    if not rep.scorable:
        return refuse(f"the dataset was rejected by the validator ({len(rep.errors)} error(s): "
                      f"{', '.join(rep.codes)}). An accuracy is not reported on a set that failed "
                      f"validation - see the findings above")
    if len(evidence) < min_photos:
        return refuse(f"only {len(evidence)} of {len(results)} photo(s) are usable evidence "
                      f"(measurable, and not a label the annotator called a guess), fewer than "
                      f"the {min_photos} needed for an accuracy that does not jump by a whole "
                      f"photo when one photo changes")

    shapes = list(SHAPES)
    conf = {a: {b: 0 for b in shapes + [UNDEFINED]} for a in shapes + [UNDEFINED]}
    for r in evidence:
        conf[r.label.shape][r.predicted] += 1

    per_class = {}
    for s in shapes:
        true_n = sum(conf[s].values())
        pred_n = sum(conf[a][s] for a in shapes)
        tp = conf[s][s]
        rec = tp / true_n if true_n else None
        pre = tp / pred_n if pred_n else None
        per_class[s] = {"support": true_n, "predicted": pred_n, "precision": pre, "recall": rec,
                        "f1": (2 * pre * rec / (pre + rec)) if pre and rec else None}

    thin = [s for s in shapes if per_class[s]["support"] < MIN_PHOTOS_PER_CLASS]
    if thin:
        return refuse(f"class(es) {', '.join(thin)} have fewer than {MIN_PHOTOS_PER_CLASS} photos, "
                      f"so their precision and recall would be a coin toss. No accuracy is reported")
    never = [s for s in shapes if per_class[s]["predicted"] == 0]
    if never:
        return refuse(f"no photo measured as {', '.join(never)}. An accuracy over the classes that "
                      f"did appear would not be an accuracy over the taxonomy")
    if n_subjects < MIN_SUBJECTS:
        return refuse(f"the {len(evidence)} usable photos are {n_subjects} distinct subject(s). "
                      f"With fewer than {MIN_SUBJECTS} people this measures one person's photos, "
                      f"not a classifier")

    correct = sum(conf[s][s] for s in shapes)
    return Score(True, results, evidence, correct / len(evidence), per_class, conf, report=rep,
                 n_subjects=n_subjects)


def print_report(rep: Report) -> None:
    print(rep.text())


def _cell(text: str, width: int) -> str:
    """A table cell that fits its column. Truncation is marked with a '~' so a name cut short is
    visible as cut short rather than read as the whole thing."""
    text = str(text)
    return text if len(text) <= width else text[:width - 1] + "~"


def print_score(sc: Score, show_rows: bool = True) -> None:
    """Print the per-photo detail, the confusion matrix and the per-class rates - or the reason
    there is no accuracy. Every disagreement prints the `rule` string that produced it, so a reader
    can see whether the label or the measurement is the questionable one.

    On a set that passed, disagreements are printed and the accuracy is still printed: a conflict
    that survived validation is a warning, not a stop. On a set that failed, nothing is printed as
    a result - the counts are still shown because they are facts, and they are labelled as such.
    """
    if sc.report is not None:
        r = sc.report
        print(f"validated {len(r.rows)} row(s): {len(r.errors)} error(s), "
              f"{len(r.warnings)} warning(s)")
        for f in r.findings:
            print(f"  [{f.severity:7}] {f.code}: {f.message}")
        print()

    if show_rows:
        print(f"{'photo':<28}{'subject':<24}{'label':<19}{'measured':<19}{'tgt':<5}"
              f"{'s/w/h px':>21}  detail")
        print("-" * 142)
        excluded_ids = {id(r) for r in sc.excluded}
        for x in sc.results:
            m = x.measured or {}
            widths = (f"{m['shoulder']:.0f}/{m['waist']:.0f}/{m['hip']:.0f}"
                      if m and "shoulder" in m else "-")
            if not x.scored:
                mark = "INDETERMINATE" if x.predicted == INDETERMINATE else "NOT MEASURED"
            elif id(x) in excluded_ids:
                mark = "excluded (guess)"
            elif x.ok:
                mark = "ok"
            else:
                mark = "CONFLICT"
            print(f"{_cell(Path(x.label.photo).stem, 28):<28}{_cell(x.label.subject, 24):<24}"
                  f"{x.label.shape:<19}{x.predicted:<19}{x.label.target:<5}{widths:>21}"
                  f"  {mark} {x.rule}")
        print()

    # Reproducibility. A body shape is a property of the person, so the same subject measured the
    # same way has to come back the same shape. Printed before the score and whether or not there
    # is one, because it is the finding that explains a withheld score.
    cons = subject_consistency([x.label for x in sc.results],
                               {x.label.photo: (x.predicted, x.rule, x.label.target)
                                for x in sc.results})
    if cons["judged"]:
        print("reproducibility - one person, measured one way, must give one shape")
        print(f"  {'subject':<16}{'tgt':<7}{'n':>4}{'modal':>20}{'agreement':>11}  shapes")
        for (subject, target), g in sorted(cons["groups"].items()):
            if g["n"] < MIN_PHOTOS_PER_SUBJECT:
                continue
            flag = "" if len(g["shapes"]) == 1 else "   <-- UNSTABLE"
            print(f"  {subject:<16}{target:<7}{g['n']:>4}{g['modal']:>20}{g['agreement']:>10.0%}"
                  f"  {', '.join(f'{k} x{v}' for k, v in g['shapes'].items())}{flag}")
        if cons["unstable"]:
            print(f"  {len(cons['unstable'])} of {cons['judged']} subject(s) disagree with "
                  f"themselves. A body shape cannot change between photos of one person, so an "
                  f"accuracy over people does not mean anything until this is fixed.")
        else:
            print("  every subject reproduces. The measurement is at least self-consistent, "
                  "which is the floor an accuracy has to stand on.")
        print()

    if not sc.scored:
        print("NO ACCURACY REPORTED")
        print(f"  reason: {sc.withheld_because}")
        print(f"  {sc.n_measurable} of {sc.n_photos} photos measured; "
              f"{len(sc.evidence)} of those are usable as evidence; "
              f"{sc.n_subjects} distinct subject(s) among them.")
        print("  That is the correct output for a dataset this size. More photos of more people")
        print("  is the fix; re-running the scorer cannot make the number true.")
        return

    shapes = list(SHAPES)
    head = f"{'label \\ measured':<21}" + "".join(f"{s[:10]:>12}" for s in shapes) \
        + f"{'undefined':>12}{'total':>8}"
    print("confusion matrix (counts over the photos the accuracy was computed on - facts about "
          "this set, not a score)")
    print(head)
    print("-" * len(head))
    for a in shapes:
        print(f"{a:<21}" + "".join(f"{sc.confusion[a][b]:>12}" for b in shapes)
              + f"{sc.confusion[a][UNDEFINED]:>12}{sum(sc.confusion[a].values()):>8}")
    print("-" * len(head))
    print(f"{'predicted':<21}"
          + "".join(f"{sum(sc.confusion[a][b] for a in shapes):>12}" for b in shapes)
          + f"{sum(sc.confusion[a][UNDEFINED] for a in shapes):>12}{len(sc.evidence):>8}")

    print()
    print(f"{'class':<21}{'prec':>8}{'recall':>8}{'f1':>8}{'support':>9}{'predicted':>11}")
    print("-" * 65)
    fmt = lambda v: f"{v:.3f}" if v is not None else "-"  # noqa: E731
    for s in shapes:
        c = sc.per_class[s]
        print(f"{s:<21}{fmt(c['precision']):>8}{fmt(c['recall']):>8}{fmt(c['f1']):>8}"
              f"{c['support']:>9}{c['predicted']:>11}")
    print()
    n_ok = sum(sc.confusion[s][s] for s in shapes)
    print(f"accuracy: {sc.accuracy:.1%}   {n_ok}/{len(sc.evidence)} photos measured as their "
          f"label, {len(sc.evidence) - n_ok} not")
    n_excl = len(sc.excluded)
    if n_excl:
        print(f"excluded from the number: {n_excl} row(s) - "
              + ", ".join(sorted({("unmeasurable" if not r.scored else f"confidence "
                                  f"{r.label.confidence:.2f}") for r in sc.excluded})))
    print(f"subjects: {sc.n_subjects} distinct people over {len(sc.evidence)} photos. Quote that "
          f"number with the accuracy - it is what")
    print("  says whether the number is about people in general or about this handful of them.")


# ============================================================ synthetic data

# Label ids from change_clothes.LABELS. Spelled out here rather than imported so this module has no
# dependency on a diffusion pipeline: all it needs is which ids the silhouette keeps.
LABEL_TORSO, LABEL_SKIRT, LABEL_BAG, LABEL_LEGS, LABEL_ARM = 4, 5, 16, 12, 14


def width_profile(f: np.ndarray, shoulder: float, waist: float, hip: float) -> np.ndarray:
    """Breadth of a synthetic body at each point along the shoulder->hip span.

    Modelled on test_body_metrics.width_profile: flat at the shoulder above 0.10, ramping to the
    waist by 0.60, flat waist to 0.76, then out to the hip by 0.88. The flats matter. The
    measurement searches +/-0.07 around its anchors (0.04 shoulder, 0.68 waist, 0.95 hip) and takes
    a min or max, so a plateau inside that band is what makes it return the width that was drawn
    rather than whatever happens to be nearby.
    """
    w = np.full(f.shape, hip, float)
    w = np.where((f >= 0.76) & (f < 0.88), waist + (hip - waist) * (f - 0.76) / 0.12, w)
    w = np.where((f >= 0.60) & (f < 0.76), waist, w)
    w = np.where((f >= 0.10) & (f < 0.60), shoulder + (waist - shoulder) * (f - 0.10) / 0.50, w)
    return np.where(f < 0.10, shoulder, w)


def body_ratios(shape: str, rng: np.random.Generator,
                near_boundary: bool = False) -> tuple[float, float]:
    """(waist/hip, shoulder/hip) for one synthetic body of a named shape.

    Drawn `MEASUREMENT_MARGIN` inside the shape's own region AND that far inside the `ANATOMY`
    bounds, checked with `plausibility(..., "body")` - the gate every body-target label has to pass.
    Resampling rather than hand-solving the inequalities keeps ANATOMY the single source of truth: if
    those bounds are ever changed, this follows instead of quietly drawing bodies the gate refuses.
    The margin matters: a body drawn exactly ON a bound passes here and fails on the measured image,
    because measuring it off a raster carries a percent or two of quantisation. That is not a bug
    in either place, it is the bound being where it is, so a synthetic body must not sit on it.

    `near_boundary` deliberately pins one ratio within NEAR_BOUNDARY of its taxonomy threshold,
    because a set that only ever drew clear-cut bodies would hide the fact that those boundaries are
    a convention. Such rows are written at low confidence and excluded from the headline number.
    """
    region = SHAPE_REGIONS[shape]
    waist_edge = 0.85      # the one threshold both halves of the taxonomy share
    for _ in range(400):
        if near_boundary:
            wh = waist_edge + (NEAR_BOUNDARY if shape in ("apple", "rectangle") else -NEAR_BOUNDARY)
            lo, hi = region["shoulder_over_hip"]
            sh = float(rng.uniform(lo + MEASUREMENT_MARGIN, hi - MEASUREMENT_MARGIN))
        else:
            lo, hi = region["waist_over_hip"]
            wh = float(rng.uniform(lo + MEASUREMENT_MARGIN, hi - MEASUREMENT_MARGIN))
            lo, hi = region["shoulder_over_hip"]
            sh = float(rng.uniform(lo + MEASUREMENT_MARGIN, hi - MEASUREMENT_MARGIN))
        ratios = {"waist_over_hip": wh, "shoulder_over_hip": sh,
                  "waist_over_shoulder": wh / sh, "hip_over_shoulder": 1 / sh}
        on_the_bound = any(not lo + ANATOMY_MARGIN <= v <= hi - ANATOMY_MARGIN
                           for v, (lo, hi) in ((ratios[k], ANATOMY[k]) for k in ratios))
        if on_the_bound or plausibility({k: round(v, 3) for k, v in ratios.items()}, "body"):
            continue
        return wh, sh
    raise RuntimeError(f"could not draw a {shape} body clear of the anatomy bounds")


def render_person(shape: str, rng: np.random.Generator, tilt_deg: float = 0.0, turn: float = 1.0,
                  gap: float = 0.0, mirror: bool = False, skirt: str | None = None,
                  occluder: bool = False, near_boundary: bool = False) -> tuple[np.ndarray, dict]:
    """Render one synthetic body as (label map, pose) with breadths that are known exactly.

    `turn` is cos(yaw): it squeezes the breadths across the body's own axis, which is what a person
    turned partly side-on looks like from the front - shoulders and hips narrow together, so
    `shoulder/hip` and `waist/hip` are unchanged while `foreshorten` falls. It is applied in the
    BODY frame rather than by scaling image x, so the shoulder-to-hip axis and the pose landmarks
    stay exact whatever the turn.

    `skirt` is "tucked" (straight skirt or trousers: present, but no wider than the hip, so the fit
    silhouette at the hip IS the hip) or "flared" (an A-line skirt, already wider than the hip where
    the hip line is sampled - the reason a "fit" label on a skirt is a statement about the outfit).
    `occluder` adds two objects beside the shoulders that are NOT excluded from the silhouette,
    which splits the shoulder line into several runs, which is how a real photo fails to measure.
    `gap` is a fraction of the hip breadth.

    Returns mode-L labels (pixel value = label id) and the array-shaped pose: the exact pair
    `analyze_person.py` writes and `measure_photo()` reads back.
    """
    wh, sh = body_ratios(shape, rng, near_boundary)
    hip = float(rng.uniform(280.0, 340.0))
    shoulder, waist = sh * hip, wh * hip
    span = float(rng.uniform(430.0, 560.0))
    down = np.array([np.sin(np.deg2rad(tilt_deg)), np.cos(np.deg2rad(tilt_deg))])
    across = np.array([down[1], -down[0]])
    cx, cy = float(span * 1.30), float(span * 0.50)

    size = int(round(span * 2.6))
    yy, xx = np.mgrid[0:size, 0:size].astype(float)
    rel = np.stack([xx - cx, yy - cy], -1)
    f = (rel @ down) / span
    lat = np.abs(rel @ across)
    top = np.array([cx, cy], float)

    # torso
    torso_w = width_profile(f, shoulder, waist, hip) * turn
    torso = (f >= 0.0) & (f <= 1.0) & (lat <= torso_w / 2)
    # legs: taper from the hip to about half of it by the knee, with a gap between them
    leg_w = np.maximum(hip * (1.0 - 0.45 * np.clip(f - 1.0, 0.0, 1.0)), 1.0) * turn
    legs = (f > 1.0) & (f <= 1.62) & (lat <= leg_w / 2)
    if gap > 0:
        legs &= lat > (gap * hip * turn / 2)
    # arms: a bar hugging each side of the torso, labelled left_arm so the silhouette drops it
    arm_w = 0.16 * shoulder * turn
    arms = (f >= -0.01) & (f <= 0.78) & (lat > torso_w / 2) & (lat <= torso_w / 2 + arm_w)
    # objects beside the shoulders that the silhouette does NOT know how to exclude
    thing_inner = torso_w / 2 + 2.2 * arm_w
    things = (f >= -0.02) & (f <= 0.22) & (lat >= thing_inner) & (lat <= thing_inner + 0.20 * hip * turn)

    labels = np.zeros((size, size), np.uint8)
    labels[torso | legs] = LABEL_TORSO
    labels[arms] = LABEL_ARM
    if skirt:
        if skirt == "flared":
            # Wide from the waist down, so it is already wider than the hip where the hip line is
            # sampled at 0.88-1.02 of the span. This is the shape that makes a "fit" measurement
            # untrustworthy as a body measurement.
            skirt_w = hip * turn * (1.0 + 0.9 * np.clip((f - 0.62) / 0.5, 0.0, 1.0))
            skirt_m = (f > 0.62) & (f <= 1.55) & (lat <= skirt_w / 2)
        else:
            skirt_m = (f > 1.02) & (f <= 1.55) & (lat <= hip * turn / 2)
        labels[skirt_m] = LABEL_SKIRT
    if occluder:
        labels[things] = LABEL_BAG

    # The pose, with landmark 11 on the subject's left (the right of the image for someone facing
    # the camera), which is what makes the shoulder line read near 0 rather than near 180.
    pose = {"points": np.zeros((33, 2), float), "visibility": np.ones(33), "in_frame": np.ones(33, bool)}
    for idx, sign in ((11, 1), (12, -1)):
        pose["points"][idx] = top + across * (sign * shoulder * turn / 2)
    for idx, sign in ((23, 1), (24, -1)):
        pose["points"][idx] = top + down * span + across * (sign * hip * turn / 2)
    for idx, sign in ((25, 1), (26, -1)):
        pose["points"][idx] = top + down * (span * 1.4) + across * (sign * hip * 0.35 * turn)

    if mirror:
        # A selfie: the image is flipped, so the shoulder line's angle passes through 180 and
        # `measure()` has to repair it before it reads anything. Left un-repaired it would measure
        # the same body correctly by luck and a broken repair would go unnoticed here.
        labels = labels[:, ::-1].copy()
        pose = {k: (v.copy() if isinstance(v, np.ndarray) else v) for k, v in pose.items()}
        pose["points"][:, 0] = labels.shape[1] - pose["points"][:, 0]
    return labels, pose


def write_analysis(labels: np.ndarray, pose: dict, out_dir: Path, name: str) -> None:
    """Write one photo in the layout `analyze_person.py --out <dir>` produces: report.json with the
    pose as named joints, labels.png in mode L, masks/hands.png. `measure_photo()` reads nothing
    else, so a scorer run over a synthetic set walks exactly the path it walks over real photos."""
    folder = out_dir / "analysis" / name
    (folder / "masks").mkdir(parents=True, exist_ok=True)
    report = {"image": f"photos/{name}.png", "size": [int(labels.shape[1]), int(labels.shape[0])],
              "mode": "synthetic", "pose": {}}
    for name_joint, idx in (("l_shoulder", 11), ("r_shoulder", 12), ("l_hip", 23), ("r_hip", 24),
                            ("l_knee", 25), ("r_knee", 26)):
        report["pose"][name_joint] = {
            "xy": [round(float(pose["points"][idx, 0]), 1), round(float(pose["points"][idx, 1]), 1)],
            "visibility": round(float(pose["visibility"][idx]), 3),
            "in_frame": bool(pose["in_frame"][idx])}
    (folder / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    Image.fromarray(labels, "L").save(folder / "labels.png")
    Image.fromarray(np.zeros(labels.shape, np.uint8), "L").save(folder / "masks" / "hands.png")


def write_preview(labels: np.ndarray, out_dir: Path, name: str) -> None:
    """A viewable picture of one label map, so the generated set can be eyeballed. It is an output
    for a human, never an input: the scorer reads labels.png, exactly as it does for real photos."""
    rgb = np.full(labels.shape + (3,), 32, np.uint8)
    for lab, colour in ((LABEL_TORSO, (196, 168, 150)), (LABEL_SKIRT, (86, 104, 196)),
                        (LABEL_ARM, (140, 104, 86)), (LABEL_BAG, (210, 210, 90))):
        rgb[labels == lab] = colour
    (out_dir / "photos").mkdir(parents=True, exist_ok=True)
    Image.fromarray(rgb, "RGB").save(out_dir / "photos" / f"{name}.png")


def generate(out_dir: str | Path, seed: int = 7, subjects_per_shape: int = 4) -> Path:
    """Write a synthetic labelled set with known ground truth and return the label file path.

    Three views per subject - front, leaning, turned - with a different target on each, and one
    photo in three mirrored as a selfie. With 4 subjects per shape that is 60 photos over 20
    people, comfortably past every minimum in this module, so the scorer is expected to produce a
    number rather than refuse. `test_body_dataset.py` uses fewer, to keep the test quick, and to
    prove the smaller set is refused rather than scored.

    The label written is the TRUE shape and the measurement is expected to recover it, which is
    what makes this a test of the scorer rather than a restatement of the generator. One body per
    shape is drawn close to a taxonomy threshold and labelled at low confidence: the taxonomy's
    boundaries are a convention, and a set that only ever drew clear-cut bodies would hide that.
    """
    out = Path(out_dir)
    (out / "photos").mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    rows: list[PhotoLabel] = []
    views = (("front", dict(tilt_deg=0.0, turn=1.0)),
             ("leaning", dict(tilt_deg=13.0, turn=1.0)),
             ("turned", dict(tilt_deg=4.0, turn=0.62)))
    for si in range(subjects_per_shape):
        near = si == subjects_per_shape - 1   # the last subject of each shape sits on a threshold
        for shape in SHAPES:
            subject = f"{shape.replace(' ', '_')}_s{si + 1}"
            # One target per SUBJECT, not per photo. Both targets are legitimate descriptions of the
            # same person, but a set that mixes them inside one subject is measuring two different
            # things and pooling the rates - which is exactly what the validator warns about, so the
            # generator does not do it either.
            target = "fit" if si % 2 == 0 else "body"
            for vi, (view, kw) in enumerate(views):
                labels, pose = render_person(
                    shape, rng, gap=float(rng.uniform(0.0, 0.22)), mirror=bool((si + vi) % 2 == 0),
                    skirt="tucked" if target == "fit" else None,
                    occluder=(vi == 2 and si % 3 == 0), near_boundary=near, **kw)
                name = f"{subject}_{view}"
                write_analysis(labels, pose, out, name)
                write_preview(labels, out, name)
                rows.append(PhotoLabel(
                    line=0, photo=f"photos/{name}.png", subject=subject, shape=shape, target=target,
                    confidence=LOW_CONFIDENCE - 0.2 if near else 0.9, annotator="synthetic",
                    note="drawn within 2% of a taxonomy threshold" if near
                         else "clear of every threshold"))
    path = out / "labels.jsonl"
    path.write_text(f"# {FORMAT} - see docs/BODY_DATASET.md\n"
                    + "\n".join(json.dumps(r.to_dict()) for r in rows) + "\n", encoding="utf-8")
    return path


# ============================================================ CLI

def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    g = sub.add_parser("generate", help="write a synthetic set with known ground truth")
    g.add_argument("out", type=Path)
    g.add_argument("--seed", type=int, default=7)
    g.add_argument("--subjects-per-shape", type=int, default=4)

    for name, help_text in (("validate", "check a label file and the set as a whole"),
                            ("score", "measure every photo and report the confusion matrix")):
        p = sub.add_parser(name, help=help_text)
        p.add_argument("labels", type=Path)
        p.add_argument("--analysis", type=Path, default=None,
                       help="analyze_person output root: one folder per photo holding report.json "
                            "and labels.png, used to cross-check labels against measurements")
        if name == "score":
            p.add_argument("--min-photos", type=int, default=MIN_SCORE_PHOTOS,
                           help="fewer measurable photos than this and no accuracy is reported")
            p.add_argument("--quiet", action="store_true", help="skip the per-photo table")

    args = ap.parse_args(argv)

    if args.cmd == "generate":
        path = generate(args.out, args.seed, args.subjects_per_shape)
        n = sum(1 for line in path.read_text(encoding="utf-8").splitlines()
                if line.strip() and not line.startswith("#"))
        print(f"wrote {path} ({n} rows)")
        print(f"validate: venv\\Scripts\\python.exe scripts/body_dataset.py validate {path} "
              f"--analysis {args.out / 'analysis'}")
        return 0

    if args.cmd == "validate":
        rep = validate_file(args.labels, args.analysis)
        print_report(rep)
        return 0 if rep.scorable else 1

    sc = score(args.labels, args.analysis, getattr(args, "min_photos", MIN_SCORE_PHOTOS))
    print_score(sc, show_rows=not getattr(args, "quiet", False))
    return 0 if sc.scored else 3


if __name__ == "__main__":
    raise SystemExit(main())
