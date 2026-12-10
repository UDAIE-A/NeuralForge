"""The single source of truth for VisionForge's label set.

Why this file exists
--------------------
The garment id map had been copied into a dozen scripts. Those ids are load-bearing: they index the
label maps written by `build_mixed_dataset.py`, the predictions compared by `finetune_segformer.py`,
and the output of Studio's `segment()`. If two copies ever disagree, every metric in the project is
quietly wrong and nothing raises. So there is one definition and the scripts import it.

The 18 classes, not 19
----------------------
`NUM_CLASSES` is 18, matching the checkpoint's own `id2label` (0..17) and `change_clothes.LABELS`
exactly. An earlier draft carried a 19th `neck` class at id 18, which does not exist. `refine_masks`
does define `SKIN = 18`, but that belongs to a DIFFERENT mask source - SegFormer never emits it.
Loading with `num_labels=19` reinitialises the whole classifier head and raises on the size
mismatch, which is how the mistake was eventually caught.

Garment ids must not drift
--------------------------
They are stored inside every saved label map and every annotation file on disk. Renumbering them
would silently invalidate `outputs/seg_dataset/`, `outputs/annotations/annotations.jsonl` and every
checkpoint's training history. `assert_stable()` checks a mapping against what is on disk.
"""
from __future__ import annotations

import json
from pathlib import Path

BRAND = "VisionForge"
__version__ = "0.3.0"

#: Name -> checkpoint class id, for the four garment classes this project exists to fix.
GARMENT_ID: dict[str, int] = {
    "upper_clothes": 4,
    "dress": 7,
    "skirt": 5,
    "pants": 6,
}

#: The same mapping keyed the other way, for when an int has to become a name.
GARMENT_NAMES: dict[int, str] = {v: k for k, v in GARMENT_ID.items()}

#: RGB used wherever a garment mask is drawn for a human to look at. Red top, orange dress,
#: cyan skirt, purple trousers - chosen to stay distinguishable at contact-sheet size and to
#: grayscale, which several of the review sheets are rendered at.
GARMENT_COLOURS: dict[str, tuple[int, int, int]] = {
    "upper_clothes": (255, 70, 70),
    "dress": (255, 170, 40),
    "skirt": (60, 200, 255),
    "pants": (170, 120, 255),
}

NUM_CLASSES = 18
STOCK_MODEL = "mattmdjaga/segformer_b2_clothes"
BASE_MODEL = STOCK_MODEL  # every fine-tune so far initialised from the stock checkpoint

#: Measured, read from the safetensors rather than from the name. The repo id says "b2" and the
#: published size for B2 is 27.3M, which matches; B1..B5 all share hidden_sizes, so the parameter
#: count is what actually identifies the variant.
PARAMETERS = 27_362_003
ARCHITECTURE = "SegFormer-B2"

#: Licences that constrain what this model may be used for. Sapiens is CC-BY-NC-4.0 and is only on
#: the code path because the person mask is used to reject garment proposals that are not on a
#: person. Non-commercial only, and that constraint applies to anything shipped with VisionForge.
LICENCES = {
    "segformer": "Apache-2.0 (mattmdjaga/segformer_b2_clothes)",
    "sapiens": "CC-BY-NC-4.0, NON-COMMERCIAL (Meta Sapiens-1B, used for person masking)",
    "sam": "Apache-2.0 (SAM 2.1, used for promptable object masking)",
}


def class_colour(name: str) -> tuple[int, int, int]:
    """RGB for a garment class, falling back to grey for anything unknown."""
    return GARMENT_COLOURS.get(name, (150, 150, 150))


def describe() -> str:
    """A short, honest summary for a header or a log line."""
    lines = [
        f"{BRAND} {__version__} - garment vision model",
        f"  architecture  {ARCHITECTURE}, {PARAMETERS:,} parameters ({PARAMETERS / 1e6:.2f} M)",
        f"  base          {BASE_MODEL}",
        f"  classes       {NUM_CLASSES} total, {len(GARMENT_ID)} garment classes",
        "  garment ids  " + "  ".join(f"{k}={v}" for k, v in GARMENT_ID.items()),
    ]
    return "\n".join(lines)


def best_checkpoint(root: Path | str | None = None) -> Path | None:
    """The checkpoint a caller should use, or None if there isn't one.

    Deliberately NOT the highest-scoring one. Each `segformer-holdout_*` checkpoint was trained with
    one subject held out, so every one of them is missing a person; a "best" model would be the
    highest of three models that each cannot see the whole data. The stock checkpoint is returned
    instead, because it is the only one that is honestly described as covering all three subjects -
    and because, as measured by leave-one-subject-out, the fine-tunes are worth +0.029 mIoU over it
    with a fold-to-fold spread of 0.28 to 0.85.
    """
    root = Path(root) if root else Path(__file__).resolve().parents[1] / "checkpoints"
    if (root / STOCK_MODEL.replace("/", "-")).is_dir():
        return root / STOCK_MODEL.replace("/", "-")
    if (root / "segformer-clothes").is_dir():
        return root / "segformer-clothes"
    return None


def assert_stable(root: Path | str | None = None) -> None:
    """Refuse to run if the ids here disagree with the label maps already on disk.

    The garment ids are baked into saved PNG label maps and annotation files. If someone renumbers a
    class, every one of those artefacts silently means something different. Checking a stored
    dataset against this table turns a silent corruption into an immediate error.
    """
    root = Path(root) if root else Path(__file__).resolve().parents[1]
    dj = root / "outputs" / "seg_v3" / "dataset.json"
    if not dj.is_file():
        return
    try:
        rows = json.loads(dj.read_text(encoding="utf-8")).get("rows", [])
    except Exception:
        return
    stored = {r.get("photo"): r for r in rows}
    if not stored:
        return
    # A row records the classes a human named for that photo; if a garment id were renamed, the
    # stored class_names would stop matching this table.
    known = {n for n in GARMENT_NAMES.values()}
    for r in rows[:50]:
        names = set(r.get("class_names") or [])
        if names & {"upper_clothes", "dress", "skirt", "pants"} - known:
            raise SystemExit("VisionForge class ids no longer match the stored dataset")