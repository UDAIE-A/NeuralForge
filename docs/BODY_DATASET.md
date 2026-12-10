# The body-shape dataset: format, validator, scorer

`scripts/body_dataset.py` is the tooling for a labelled body-shape set. `scripts/test_body_dataset.py`
proves it works. This file says what the format is, what makes a dataset adequate, and why the
photos collected so far cannot be one.

```
venv\Scripts\python.exe scripts\body_dataset.py generate  <dir>                      # synthetic set, known truth
venv\Scripts\python.exe scripts\body_dataset.py validate <labels.jsonl> --analysis <dir>
venv\Scripts\python.exe scripts\body_dataset.py score    <labels.jsonl> --analysis <dir>
venv\Scripts\python.exe scripts\test_body_dataset.py                               # verifies all three
```

## Inspect measurements in Studio

Put the original photos in `data/photos/`. For each photo, save an analysis
under `outputs/train_analysis/<photo-stem>/` so Studio can pair the report and
labels with the original.

```powershell
python scripts/analyze_person.py data/photos/example.jpg --out outputs/train_analysis/example
python -m webui.server
```

Open the **Inspect** tab in [Image Studio](http://127.0.0.1:8000/image).
Choose a measurement target and parser, then select **Re-measure**. Pick a
photo to inspect its overlay and failed checks. Threshold edits take effect on
the next measurement run. Studio writes the index, rendered overlays, and notes
to `outputs/inspect/`.

Use SegFormer when measuring the visible garment silhouette. The optional
Sapiens path requires the original photo and model weights and measures the
body target. [Image model setup](USAGE.md#image-studio-web-ui)

## The original 12-photo set

**The 12 photos in the original local `outputs/train_analysis` run are 12 photos of one person. They contain exactly one
body shape and cannot train or validate a classifier.**

This is not an opinion about the quality of the photos. Those photos are fine - 9 of the 12 measure
cleanly as a fit form, the pose detector works, the mirror repair works. The problem is arithmetic:
a set with one distinct subject has one body shape in it, however many photos it holds and however
good each photo is. `test_body_metrics.py` reads 9/12 usable as `target="fit"` and 0/12 usable as
`target="body"`.

The reason this survived as "training data with every body shape" is that nothing about the
*photos* is wrong, and row-level checks cannot see it. Every row has a valid label, every label is
in the taxonomy, nothing is duplicated. The failure only exists at the level of the whole set. That
is why `validate_labels()` looks at the set and not just the rows, and why the scorer refuses to
print an accuracy on it. Run against those 12 photos it prints:

```
[error  ] too-few-subjects: 1 distinct subject(s) across 12 photo(s), covering 1 shape label(s).
          Row-level checks pass on this and it is still not a dataset: 12 photos of one person is
          one shape seen 12 times, and no classifier can be trained or validated on it
...
NO ACCURACY REPORTED
  reason: the dataset was rejected by the validator (1 error(s): too-few-subjects). An accuracy is
          not reported on a set that failed validation - see the findings above
  9 of 12 photos measured; 0 of those are usable as evidence; 0 distinct subject(s) among them.
```

## Reproducibility - the check that needs no labels at all

`too-few-subjects` says the set is too small. It does not say the *measurement* is trustworthy, and on
these 12 photos the two problems are separate: label the set correctly and it still fails.

A body shape is a property of the person, not of the photo. So if the same subject, measured the same
way, comes back as two different shapes, then either the measurement is noisy or the labels are wrong -
and an accuracy over people is meaningless while that is true. This is the only check in the file that
needs no correct labels to fail: it compares the pipeline against itself.

On the 12 photos, labelled `target="body"` so the Sapiens mask is used:

```
[error  ] subject-inconsistent: 1 of 1 subject(s) measured as a body came back as more than one shape:
          S1 -> hourglass x3, inverted triangle x2, pear x1 (modal hourglass, agreement 50%). A body
          shape is a property of the person, so the pipeline disagreeing with itself about one person
          means an accuracy over people is not measurable yet

reproducibility - one person, measured one way, must give one shape
  subject         tgt       n               modal  agreement  shapes
  S1              body      6           hourglass       50%  hourglass x3, inverted triangle x2, pear x1   <-- UNSTABLE
  1 of 1 subject(s) disagree with themselves. A body shape cannot change between photos of one person, so an
  accuracy over people does not mean anything until this is fixed.
```

One person, four answers. The shoulder-to-hip ratio is stable (0.90-1.16, correctly "even"); the
**waist** is what moves, swinging `waist/hip` over 0.60-0.84 for one unchanged body, because it is the
narrowest row in a band and a hip's rotation or a hand on the waist moves it. The taxonomy's
"waist defined" boundary sits at 0.85, inside that spread, so the label flips on noise.

Three rules keep this honest:

- **grouped by `(subject, target)`** - `fit` and `body` are never compared with each other. A fit form
  legitimately changes with the outfit: one person in a coat and in a swimsuit really are two fit
  forms. That disagreement is reported as `info`, not as an error.
- **`MIN_PHOTOS_PER_SUBJECT = 3`** - two photos of someone is not evidence of instability.
- **unmeasurable photos are excluded** - a photo that could not be measured says nothing either way.

This is the floor an accuracy has to stand on. A set can be large, well balanced, correctly labelled and
still produce a meaningless number if the pipeline disagrees with itself about each person in it.

Exit code 3. No accuracy figure anywhere in the output, by construction.

## The format: one JSON object per line

JSONL, not a single JSON array, for one reason: a labelling session gets interrupted. With one row
per line a half-finished pass is still usable and a single malformed line costs one photo instead of
the whole file. The validator reports rejected lines and carries on with the rest.

```json
# body_shape_labels/v1 - see docs/BODY_DATASET.md
{"photo": "s07_front.jpg", "subject": "s07", "shape": "pear", "target": "fit", "confidence": 0.9, "annotator": "kd", "note": "straight skirt"}
{"photo": "s07_side.jpg",  "subject": "s07", "shape": "pear", "target": "fit", "confidence": 0.9}
{"photo": "s12_01.jpg",    "subject": "s12", "shape": "rectangle", "target": "body", "confidence": 0.5, "measurements": {"shoulder_cm": 41.0, "waist_cm": 84.0, "hip_cm": 92.0}}
```

| field | required | meaning |
|---|---|---|
| `photo` | yes | the photo's file name, or a path relative to the label file |
| `subject` | yes | **the person**. Not the session, not the folder. This field is the one that makes the other photos independent data, and it is what the "12 photos of one person" check reads. |
| `shape` | yes | one of `hourglass`, `pear`, `apple`, `rectangle`, `inverted triangle` |
| `target` | no (`fit`) | `fit` = the clothed form, `body` = the person. See below - this is not optional in practice. |
| `confidence` | no | 0..1. Below 0.6 the row is excluded from any headline number and still printed. Use it when the photo is ambiguous. |
| `annotator` | no | who labelled it, for a second opinion later |
| `note` | no | anything a person needs to know about this row |
| `analysis` | no | path to this photo's saved analysis, when it is not `<analysis root>/<photo stem>/` |
| `measurements` | no | all three of `shoulder_cm`, `waist_cm`, `hip_cm` **breadths** (not circumferences), from a tape measure. The only evidence in the file that is not derived from the photo. |

Unknown fields are kept, not dropped - an unrecognised field usually means something was written
that the validator has not heard of, and losing it would hide that. `null` and empty strings are
treated as absent. `#` starts a comment line, and blank lines are free, so a file can carry notes.

Adding a photo is two commands and one line:

```
venv\Scripts\python.exe scripts\analyze_person.py photos\s07_side.jpg --out outputs\shape_analysis
echo {"photo": "s07_side.jpg", "subject": "s07", "shape": "pear", "target": "fit"} >> labels.jsonl
venv\Scripts\python.exe scripts\body_dataset.py validate labels.jsonl --analysis outputs\shape_analysis
```

`validate` is the loop to run while labelling. It tells you the moment a photo is the second one
from the same person, and the moment a label disagrees with what the photo measures.

## `target`: the clothed form is not the body

Every row says which thing it is describing, and the scorer measures with exactly that target.

- **`fit`** is the clothed form - what a garment has to fit. It is what a clothed photo can actually
  give: `analyze_person.py` produces a clothes label map, and `silhouette_mask()` on it returns the
  outfit. On a person in an A-line skirt, the silhouette where the hip should be **is the skirt**.
- **`body`** is the person, and it needs a mask of the body. `measure(..., target="body")` holds the
  result to adult anatomy, so handing it a clothed mask produces violations rather than a confident
  wrong number. That refusal is the guarantee, not a failure.

On the synthetic set, an hourglass body in an A-line skirt measures as a **fit form of `pear`**:
`shoulder/hip=0.55, waist/hip=0.38`. The same pixels measured as a body are refused outright
(`hip_over_shoulder=1.809 outside 0.55-1.35 for a body`). So a `fit` label on that photo is a
statement about the outfit, and the validator reports the disagreement between it and a `body` label
as a **conflict** rather than quietly picking a winner.

The limit of this, measured: a **tucked** skirt or straight trousers is indistinguishable from the
body by silhouette alone - both measurements are usable and both give the same answer. So `target`
cannot be inferred from the image. It stays something a person states, and a dataset whose labels
never say which they mean cannot be checked.

**Consequence for collecting data:** `body` labels need body-visible photos - swimwear, fitted
clothing, or a bare-skin / body-part segmentation pass. The clothes parser gives 0 of the 12 current
photos usable as a body, so a `body`-labelled set cannot be built out of clothed photos at all.
Either collect body-visible photos, or label the set `fit` throughout and say so in every summary
of what it describes.

## The taxonomy is a convention, and here is where it is soft

`body_shape()` names a shape from two breadth ratios:

```
waist/hip > 0.85   ->  no defined waist:  apple  (shoulder/hip < 0.95)  |  rectangle  (>= 0.95)
waist/hip <= 0.85  ->  defined waist:     pear (shoulder/hip <= 0.90) | hourglass (0.90..1.05) | inverted triangle (>= 1.05)
```

Known limits, none of which this tooling can fix:

- **There is no `diamond`.** It cannot be told from `hourglass` in a single 2D photo - the only
  difference is where the widest point sits, and a photo does not say. `diamond` is rejected by the
  validator with that explanation, and nothing in this tooling invents a sixth class.
- **The boundaries are drawn by eye.** `waist/hip = 0.85` is a convention. The synthetic set draws
  one subject per shape within 2% of that threshold, on purpose: those rows come out labelled at
  confidence 0.4, get excluded from the accuracy, and are still printed with their `rule` so the
  flip is visible rather than hidden.
- **The taxonomy is about breadths, not about people.** A 6th class invented later would need this
  file and `SHAPES` updated together; `test_body_dataset.py` asserts that `body_shape()` emits
  exactly these five plus `undefined`, so the two cannot drift apart unnoticed.

Every disagreement the scorer prints carries the `rule` string that produced it - the two ratios and
which side of which threshold they fell on. Near a threshold the label and the measurement are both
defensible, and that is a judgement for a person, not for the scorer.

## What makes a dataset adequate

The thresholds in `body_dataset.py` are honesty floors, not statistical targets. A confusion matrix
over 12 photos of one person is a table, not a measurement.

| requirement | code floor | what it is for |
|---|---|---|
| distinct subjects | **5** (`MIN_SUBJECTS`) | hard floor; below this the scorer refuses to report accuracy |
| subjects per class | **2** (`MIN_SUBJECTS_PER_CLASS`) | one person per class is an anecdote |
| photos per class | **3** (`MIN_PHOTOS_PER_CLASS`) | precision on support 1 is a coin toss |
| usable evidence photos | **12** (`MIN_SCORE_PHOTOS`) | below this one photo moves the accuracy by 8% or more |
| label/measure conflicts | **<= 20%** (`MAX_CONFLICT_RATE`) | above this, the set is measuring something other than what it claims |

Those floors are where "refuse to answer" starts. They are **not** enough to make a claim. To say
anything you want roughly:

- **10 or more distinct people per shape, 50 people total.** A 5-class problem with 2 people per
  class cannot distinguish "the classifier learned the shapes" from "the classifier learned the two
  people".
- **3-5 photos per person**, in different poses, ideally different outfits. Within-person variation
  is what tells you whether the measurement survives a lean or a turn - and the current 12 photos
  show exactly why that matters (5 of 12 are mirrored selfies).
- **Both targets labelled deliberately**, or one throughout. Mixing them in one subject is reported.
- **Photos that measure.** On the current set 3 of 12 are unmeasurable because the shoulder or hip
  line is split into several runs - an arm or a bag that the silhouette did not exclude. Expect to
  discard some fraction and budget for it.
- **Some recorded centimetres.** `measurements` in cm is the only evidence in the file that does not
  come from the photo. With it, a label/measurement conflict can be settled. Without it, every
  conflict is a stalemate that a person has to resolve by eye.

**A note on subject-disjoint evaluation.** The scorer reports the distinct-subject count next to any
accuracy, and the accuracy is withheld below 5 subjects. If you later train on this data, hold out
whole subjects, never whole photos - 12 photos of one person split 8/4 across two sets measures the
split, not the model.

## What the scorer will not do

It refuses, and says why, when:

- the validator rejected the dataset (one subject, a class with too few photos, a subject with two
  shapes, a rejected row, too many conflicts)
- fewer than `MIN_SCORE_PHOTOS` photos are usable evidence
- any class has fewer than `MIN_PHOTOS_PER_CLASS` photos
- no photo measured as one of the classes - an accuracy over the classes that happened to appear
  would not be an accuracy over the taxonomy
- no analysis folder was given, so nothing was measured at all

It also keeps out of the number, rather than counting as errors:

- photos it could not measure (`undefined`, with the reason)
- rows the annotator recorded below confidence 0.6

A refusal is a first-class answer, not a failure. `Score.scored` is False, `accuracy` is None, and
the CLI exits 3 (`validate` exits 1, a scored run exits 0). The per-photo table and the counts are
still printed, labelled as facts about the set rather than as a score, because a confusion matrix is
useful for seeing *what* is wrong even when the accuracy would be meaningless.

## Synthetic ground truth, and what it does not prove

`generate()` draws bodies of a known shape - breadths exact, several subjects per shape, leaning,
turned, mirrored, some with a leg gap, some with an object beside the shoulders that stops the
measurement - and writes them in the layout `analyze_person.py` writes, so the scorer reads them
through the identical code path it uses for real photos. Measured result: **40 of 40 usable photos
across 15 subjects classified correctly, 5/5 classes with perfect precision and recall.** Ten
occluded photos came back `undefined` rather than a wrong class. Fifteen near-boundary photos were
excluded as guesses.

What that proves: the measurement, the target routing, the label parsing and the scoring arithmetic
are correct, and the refusal paths fire. What it does **not** prove: anything about whether the
taxonomy matches real bodies. Those are the shapes the generator was told to draw. Only real photos
answer that.

## What is uncertain

- **The 20% conflict rate** is a judgement, not a measurement. It is a guard against a systematic
  disagreement being averaged away; a set with one genuine boundary case and a set with one
  systematic error are treated the same way.
- **`MIN_SCORE_PHOTOS = 12`** is where an accuracy stops moving by a whole photo. It is not derived
  from a power calculation, because with a 5-class problem and this much within-class variation there
  is no honest power calculation to make yet.
- **The guess filter** (confidence < 0.6 excludes a row) is a policy. On the synthetic set it did not
  have to rescue the number - the near-boundary rows all happened to classify correctly anyway - so
  its effect on a real set is untested.
- **Nothing here has been run against a set of real body shapes**, because no such set exists yet.
  The first real one will almost certainly produce conflicts the synthetic set cannot: mask leaks,
  arms not excluded, and photos where the annotator and the measurement disagree about which target
  they meant.
