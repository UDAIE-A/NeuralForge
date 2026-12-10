"""Pre-fill the annotation tool with garment regions, so a person only has to NAME them.

The problem this solves, stated plainly
--------------------------------------
The model finds garments well - mask IoU 0.910 against human labels - and names them badly:
garment mIoU 0.347, with `skirt` never leaving ~0.0. Those are two separate problems, and the
training data only fixes the second one if it contains names a human chose.

Pseudo-labelling does not fix it. The model names its own regions, so a striped top it calls `dress`
comes back as `dress` in the training set, and training on that reproduces the error - it is
confirmation bias with extra steps. `garment_geometry.py` was written to get names from an
INDEPENDENT source and was measured and rejected: Sapiens' `Lower_Clothing` is absent on almost
every photo of this wardrobe (lower reach 0.00 on 8 of 8 sampled), and its `Upper_Clothing` swallows
whole saris and one-piece garments.

So the names have to come from a person. The expensive part of labelling is not the naming, it is
drawing the outline - and that is the part the model is good at. This script runs the model over a
folder, keeps only regions that pass the mechanical gate, and writes them into the annotation tool's
own region cache. The page then opens with the garment already drawn and the human's whole job is
to click the right class, or reject the region.

What this deliberately does NOT do
----------------------------------
It does not write into `outputs/annotations/`. That file is human ground truth for the nuveksha set
and is the evaluation set for everything else in this project; a model guess landing in it would
destroy the only trustworthy number available. The prefill lands in `outputs/prefill/<subject>/`,
which the annotation page can be pointed at with `--out`, and every row is marked
`source: "model_prefill"` with the class the model guessed, so the correction rate is measurable
rather than assumed.

Every stored region is the real mask, not a box, so the page draws exactly what would be trained on.

Usage:
    venv\\Scripts\\python.exe scripts\\prefill_annotations.py --photos C:/.../train/1 --limit 120
    venv\\Scripts\\python.exe scripts\\prefill_annotations.py --photos C:/.../train/3 --stride 8
    venv\\Scripts\\python.exe scripts\\annotate_garments.py --serve --out outputs/prefill/s1
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
# The repo root as well, so `visionforge` - the garment model's own package - is importable. Without
# this the import below fails with a bare ModuleNotFoundError that says nothing about which of the two
# paths was wrong.
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from progress import progress  # noqa: E402
from pseudo_label_set import (MAX_FRAC, MIN_FRAC, MIN_PERSON_FRAC,  # noqa: E402
                              cloth_score, cut_head, predict, solid, solid_parts)

# One definition, in `visionforge.config`. These ids are baked into every label map and annotation
# file on disk, so a second copy of this dict is a silent correctness bug rather than untidiness.
# VisionForge is the garment vision model; `neuralforge/` in the same repo is an unrelated text model.
from visionforge.config import GARMENT_ID  # noqa: E402


def parts_for(raw: np.ndarray, max_parts: int, min_frac: float = None) -> list[np.ndarray]:
    """The cleaned class mask, split into up to `max_parts` SEPARATE regions.

    `--components 1` reproduces the original single-largest behaviour exactly, so the checkpoints
    already trained keep matching the data they were trained on.
    """
    if max_parts <= 1:
        m = solid(raw, min_frac=min_frac)
        return [m] if m is not None else []
    return solid_parts(raw, max_parts, min_frac=min_frac)


def _bbox(m: np.ndarray) -> tuple[int, int, int, int]:
    ys, xs = np.nonzero(m)
    return int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1


def _overlap(a: np.ndarray, b: np.ndarray) -> float:
    """Overlap over the smaller area, so a small region inside a large one still counts as a dupe."""
    inter = float((a & b).sum())
    return inter / max(1.0, float(min(int(a.sum()), int(b.sum()))))
MIN_ON_PERSON = 0.55
MIN_FLIP_AGREE = 0.90
HEAD_REJECT_PCT = 25.0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--photos", type=Path, required=True)
    ap.add_argument("--subject", default="", help="name for the store; defaults to the folder name")
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--ckpt", type=Path, default=ROOT / "checkpoints" / "segformer-finetune" / "best")
    ap.add_argument("--limit", type=int, default=100)
    ap.add_argument("--stride", type=int, default=1)
    ap.add_argument("--size", type=int, default=768)
    ap.add_argument("--flip-agree", type=float, default=MIN_FLIP_AGREE)
    ap.add_argument("--on-person", type=float, default=MIN_ON_PERSON)
    ap.add_argument("--min-frac", type=float, default=MIN_FRAC,
                    help="smallest region as a fraction of the frame. The stock 1.2%% may be what "
                         "drops a genuine crop top, which reads as 'second garment unproposed'")
    ap.add_argument("--components", type=int, default=1,
                    help="how many connected components per class to keep. 1 keeps only the largest "
                         "and leaves a second garment unproposed, which becomes background once the "
                         "stock garment classes are cleared - see solid_multi")
    ap.add_argument("--min-cloth", type=float, default=55.0,
                    help="reject a region with less than this %% Sapiens clothing; catches the "
                         "blanket and floor that on_person passes at 0.98 (see cloth_score)")
    ap.add_argument("--max-bg", type=float, default=12.0)
    a = ap.parse_args()

    subject = a.subject or a.photos.name
    out = a.out or ROOT / "outputs" / "prefill" / subject
    out.mkdir(parents=True, exist_ok=True)
    (out / "regions").mkdir(exist_ok=True)

    import torch

    if not torch.cuda.is_available():
        raise SystemExit("no CUDA device")
    import base64
    import io

    from PIL import Image
    from transformers import SegformerForSemanticSegmentation, SegformerImageProcessor

    from body_mask_sapiens import _keep_ids, close_trunk, part_ids, part_map, sapiens_probs

    pid = part_ids()
    keep_ids, head_ids = _keep_ids(), tuple(pid[n] for n in ("Face_Neck", "Hair"))

    files = sorted(p for p in a.photos.rglob("*")
                   if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp"})[::a.stride]
    if a.limit:
        files = files[:a.limit]
    if not files:
        raise SystemExit(f"no images under {a.photos}")

    print(f"subject   {subject}")
    print(f"{len(files)} photos from {a.photos}")
    print(f"model     {a.ckpt}")
    print(f"gate      flip-agree >= {a.flip_agree}, on-person >= {a.on_person}, "
          f"{MIN_FRAC:.1%}-{MAX_FRAC:.0%} of frame, head cut at {HEAD_REJECT_PCT:.0f}%")
    print(f"store     {out}")
    print(f"NOTE      nothing is written to outputs/annotations - that stays human truth\n")
    print("progress -> outputs/progress/runs.jsonl\n")

    proc = SegformerImageProcessor.from_pretrained("mattmdjaga/segformer_b2_clothes")
    # A missing --ckpt used to surface as an HF "Repo id must use alphanumeric chars" error about
    # 'D:\...checkpoints\segformer-finetune\best', which reads like a bug in this script rather than
    # a checkpoint that has been retired. The path is the input the caller controls, so say so.
    if not (a.ckpt / "config.json").is_file():
        raise SystemExit(
            f"no model at {a.ckpt}\n"
            f"this script PROPOSES regions and needs the fine-tuned checkpoint, because it finds\n"
            f"garments at IoU 0.910 while the stock parser does not. Point --ckpt at one:\n"
            f"  --ckpt temp/retired/segformer-finetune-epoch3/best\n"
            f"or use the stock parser with --ckpt checkpoints/segformer-clothes, accepting worse masks")
    model = SegformerForSemanticSegmentation.from_pretrained(str(a.ckpt)).to("cuda").eval()

    rows: list[dict] = []
    prepared: list[str] = []
    reasons: dict[str, int] = {}

    def note(k: str) -> None:
        reasons[k] = reasons.get(k, 0) + 1

    t0 = time.time()
    with progress("prefill regions", total=len(files), subject=subject,
                  photos=str(a.photos)) as bar:
        for p in files:
            try:
                with Image.open(p) as im:
                    src = im.convert("RGB")
                    source_px = im.size
                    img = src.resize((a.size, max(1, round(a.size * im.size[1] / im.size[0]))),
                                     Image.LANCZOS)
            except Exception:
                note("unreadable")
                bar.tick(f"{p.name}: unreadable")
                continue
            try:
                la, lb = predict(proc, model, img)
                parts = part_map(sapiens_probs(img, "cuda"))
                person = close_trunk(np.isin(parts, keep_ids), None).astype(bool)
                head = np.isin(parts, head_ids)
            except Exception as e:
                note(f"model error {type(e).__name__}")
                bar.tick(f"{p.name}: {type(e).__name__}")
                continue

            pf = float(person.mean())
            kept: list[dict] = []
            placed: list[np.ndarray] = []
            if pf >= MIN_PERSON_FRAC:
                for name, cid in GARMENT_ID.items():
                    raw = la == cid
                    if not raw.any():
                        continue
                    # Cut the face and hair out BEFORE any other test, and test the CUT mask. Every
                    # test below asks whether a region is a plausible garment, and a region holding
                    # a face fails that regardless of class.
                    cutmask, cut = cut_head(raw, head)
                    if cut > HEAD_REJECT_PCT:
                        note("mostly face or hair")
                        continue
                    # ONE REGION PER COMPONENT. Each connected component is gated on its own merits,
                    # so a t-shirt and a pair of jeans are both proposed instead of one swallowing
                    # the other. A region carries ONE class, so two different garments can only be
                    # represented as two regions - see `solid_parts` for why the earlier merged-mask
                    # version measured WORSE than not doing it.
                    for m in parts_for(cutmask, a.components, a.min_frac):
                        on = float((m & person).sum()) / max(1, int(m.sum()))
                        if on < a.on_person:
                            note("not on the person")
                            continue
                        cloth, bg = cloth_score(m, parts, pid)
                        if cloth < a.min_cloth:
                            note("not mostly cloth - the room, not the garment")
                            continue
                        if bg > a.max_bg:
                            note("mostly background")
                            continue
                        inter = float((m & (lb == cid)).sum())
                        union = float((m | (lb == cid)).sum())
                        agree = inter / union if union else 0.0
                        if agree < a.flip_agree:
                            note("flip disagreement")
                            continue
                        # A component overlapping one already kept is the same garment seen twice.
                        if any(_overlap(m, prev) > 0.6 for prev in placed):
                            note("overlaps a region already kept")
                            continue
                        x0, y0, x1, y1 = _bbox(m)
                        buf = io.BytesIO()
                        Image.fromarray(m[y0:y1, x0:x1].astype(np.uint8) * 255,
                                        "L").save(buf, "PNG", optimize=True)
                        placed.append(m)
                        kept.append({"cls": name, "bbox": [x0, y0, x1, y1],
                                     "area": int(m.sum()),
                                     "fill": round(float(m.sum()) /
                                                   max(1, (x1 - x0) * (y1 - y0)), 3),
                                     "mask": base64.b64encode(buf.getvalue()).decode(),
                                     "suggest": name, "on_person": round(on, 3),
                                     "cloth_pct": cloth, "bg_pct": bg,
                                     "flip_agree": round(agree, 3)})
            else:
                note("no person")
            note("kept" if kept else "nothing passed")

            (out / "regions" / f"{p.stem}.json").write_text(json.dumps(
                {"photo": p.name, "work_px": list(img.size), "source_px": list(source_px),
                 "regions": [{k: v for k, v in r.items() if k != "suggest"} for r in kept]}),
                encoding="utf-8")
            rows.append({"photo": p.name, "path": str(p), "work_px": list(img.size),
                         "person_pct": round(pf * 100, 2),
                         "regions": [{"cls": r["cls"], "bbox": r["bbox"], "area": r["area"],
                                      "on_person": r["on_person"], "flip_agree": r["flip_agree"]}
                                     for r in kept],
                         "source": "model_prefill", "subject": subject, "needs_review": True})
            if kept:
                prepared.append(p.name)
            bar.tick(f"{p.name}: {len(kept)} regions")

    (out / "prefill.jsonl").write_text(
        "".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    (out / "manifest.json").write_text(json.dumps(
        # Prepared photos FIRST. The page opens on the first photo with no labels, so listing a
        # photo with zero regions first means the page opens showing an empty canvas and the person
        # concludes the prefill did not work.
        {"photos": prepared + [p.name for p in files if p.name not in set(prepared)],
         "prepared": prepared,
         "photos_dir": str(a.photos), "subject": subject,
         "classes": {str(v): k for k, v in GARMENT_ID.items()},
         "prefill": True,
         "note": "regions here were proposed by the model and still need a human to confirm the "
                 "CLASS. `suggest` in prefill.jsonl records what the model guessed."},
        indent=1), encoding="utf-8")

    with_regions = [r for r in rows if r["regions"]]
    n_reg = sum(len(r["regions"]) for r in with_regions)
    dt = time.time() - t0
    print(f"\n{len(with_regions)}/{len(rows)} photos have at least one region "
          f"({len(with_regions)/max(1,len(rows)):.0%})")
    print(f"{n_reg} regions, {n_reg/max(1,len(with_regions)):.2f} per prepared photo")
    print(f"{dt/max(1,len(rows)):.2f}s per photo, {dt/60:.1f} min total")

    from collections import Counter
    c = Counter(r["cls"] for row in with_regions for r in row["regions"])
    print("\nclasses the model GUESSED - each needs a human to confirm or change:")
    for k in GARMENT_ID:
        print(f"  {k:<16}{c.get(k, 0):>5}  {c.get(k, 0)/max(1, n_reg):>5.0%}")
    print("\nwhy regions were dropped:")
    for k, v in sorted(reasons.items(), key=lambda kv: -kv[1]):
        print(f"  {v:>6}  {k}")

    print(f"\nwrote {out/'prefill.jsonl'}")
    print(f"wrote {out/'manifest.json'}")
    print(f"\nnext: open the page and name the regions -")
    print(f"  venv\\Scripts\\python.exe scripts\\annotate_garments.py --serve --out {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())