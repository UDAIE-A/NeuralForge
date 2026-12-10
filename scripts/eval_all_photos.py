"""Run the fine-tuned model over EVERY photo and check it, not just the labelled ones.

The validation set is 14 photos the model was selected on, which is not evidence of anything on its
own. This runs the whole folder and asks three separate questions, because they can all fail
differently:

  1. SCORED - the photos with human labels, scored exactly as eval_segformer.py does. This is the only
     place a number is trustworthy, and it is a small part of the set.
  2. PLAUSIBILITY - every photo, checked against rules that need no labels. A garment covering 70% of
     the frame is a segmentation failure; no garment at all on a photo of a person is a miss; a
     garment on a photo with no person is worse. These catch the collapse-to-one-class failure that a
     14-photo validation number hides.
  3. LOOKED AT - a contact sheet per page, which is the only check that catches a confident wrong
     answer. Every number in this project has been consistent with a visibly wrong result at least
     once.

The interesting case is a photo with NO human label that the model claims a garment on. Those are
free extra evidence: if the model's predictions there look right, it has generalised past the 46
photos; if they look like walls, it has not.

Usage:
    venv\\Scripts\\python.exe scripts\\eval_all_photos.py --photos C:/photos
    venv\\Scripts\\python.exe scripts\\eval_all_photos.py --photos C:/photos --sheets 0   # score only
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
# The repo root too, so `visionforge` is importable.
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from progress import progress  # noqa: E402

# One definition, in `visionforge.config` - the garment model's own package.
from visionforge.config import GARMENT_ID  # noqa: E402
from visionforge.config import GARMENT_COLOURS as COLOURS  # noqa: E402
WORK = 768
# Plausibility bounds, chosen from the human labels rather than invented: the smallest garment a
# person placed here is ~1.2% of frame and the largest ~45%.
MIN_GARMENT_PCT, MAX_GARMENT_PCT = 0.8, 60.0
MAX_ON_PERSON_FAIL = 0.35


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--photos", type=Path, required=True)
    ap.add_argument("--annotations", type=Path, default=ROOT / "outputs" / "annotations")
    ap.add_argument("--data", type=Path, default=ROOT / "outputs" / "seg_dataset")
    ap.add_argument("--ckpt", type=Path, default=ROOT / "checkpoints" / "segformer-finetune" / "best")
    ap.add_argument("--sheets", type=int, default=48, help="photos per contact-sheet page, 0 = none")
    ap.add_argument("--cell", type=int, default=200)
    a = ap.parse_args()

    import torch

    if not torch.cuda.is_available():
        raise SystemExit("no CUDA device")
    from PIL import Image, ImageDraw
    from transformers import SegformerForSemanticSegmentation, SegformerImageProcessor

    from body_mask_sapiens import body_mask

    lf = a.annotations / "annotations.jsonl"
    human: dict[str, np.ndarray] = {}
    if lf.is_file():
        dj = a.data / "dataset.json"
        rows = {}
        if dj.is_file():
            rows = {r["photo"]: r for r in json.loads(dj.read_text(encoding="utf-8"))["rows"]}
        for line in lf.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            r = json.loads(line)
            if not r.get("labels"):
                continue
            r2 = rows.get(r["photo"])
            if r2:
                human[r["photo"]] = np.asarray(Image.open(r2["label_path"]))
    print(f"human ground truth on {len(human)} photos")
    print(f"model {a.ckpt if (a.ckpt / 'config.json').is_file() else 'MISSING - use --ckpt'}")
    print(f"progress -> outputs/progress/runs.jsonl\n")

    proc = SegformerImageProcessor.from_pretrained("mattmdjaga/segformer_b2_clothes")
    model = SegformerForSemanticSegmentation.from_pretrained(str(a.ckpt)).to("cuda").eval()

    photos = sorted(p for p in a.photos.rglob("*")
                    if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp"})
    print(f"{len(photos)} photos to run\n")

    out: list[dict] = []
    panels: list[tuple] = []
    pred_counts: Counter = Counter()
    with progress("run over all photos", total=len(photos), photos=str(a.photos)) as bar:
        for p in photos:
            try:
                with Image.open(p) as im:
                    img = im.convert("RGB")
                work = img.resize((WORK, max(1, round(WORK * img.size[1] / img.size[0]))), Image.LANCZOS)
                x = proc(images=work, return_tensors="pt").to("cuda")
                with torch.inference_mode(), torch.autocast("cuda", dtype=torch.float16):
                    lg = model(**x).logits
                pred = torch.nn.functional.interpolate(
                    lg.float(), size=(work.size[1], work.size[0]), mode="bilinear",
                    align_corners=False).argmax(1)[0].cpu().numpy()
            except Exception as e:
                out.append({"photo": p.name, "error": f"{type(e).__name__}"})
                bar.tick(f"{p.name}: FAILED {type(e).__name__}")
                continue

            gmask = np.isin(pred, list(GARMENT_ID.values()))
            pct = float(gmask.mean()) * 100.0
            classes = {n: int((pred == c).sum()) for n, c in GARMENT_ID.items() if (pred == c).any()}
            for n in classes:
                pred_counts[n] += 1
            rec = {"photo": p.name, "garment_pct": round(pct, 2),
                   "classes": {k: round(100.0 * v / gmask.sum(), 1) for k, v in classes.items()},
                   "labelled": p.name in human}

            # plausibility, no labels needed
            flags = []
            if pct < MIN_GARMENT_PCT:
                flags.append(f"almost no garment ({pct:.1f}% of frame)")
            elif pct > MAX_GARMENT_PCT:
                flags.append(f"garment covers {pct:.0f}% of frame - segmentation failure")
            try:
                person = body_mask(work, device="cuda").astype(bool)
                pf = float(person.mean())
                rec["person_pct"] = round(pf * 100, 1)
                if pf < 0.02:
                    if pct > MIN_GARMENT_PCT:
                        flags.append(f"garment claimed ({pct:.0f}%) but no person detected")
                elif gmask.any():
                    on = float((gmask & person).sum()) / float(gmask.sum())
                    rec["on_person"] = round(on, 3)
                    if on < MAX_ON_PERSON_FAIL:
                        flags.append(f"only {on:.0%} of the garment is on the person")
            except Exception:
                pass

            # the only trustworthy score, where a human has labelled it
            if p.name in human:
                y = human[p.name]
                ys = np.asarray(Image.fromarray(y.astype(np.uint8)).resize(
                    (pred.shape[1], pred.shape[0]), Image.NEAREST))
                hg = np.isin(ys, list(GARMENT_ID.values()))
                if hg.any():
                    inter = float((hg & gmask).sum())
                    union = float((hg | gmask).sum())
                    rec["mask_iou"] = round(inter / union if union else 0.0, 4)
                    if inter:
                        rec["name_acc"] = round(float((pred[hg & gmask] == ys[hg & gmask]).mean()), 3)
            rec["flags"] = flags
            out.append(rec)

            ov = np.asarray(work).astype(np.float32)
            for n, cid in GARMENT_ID.items():
                m = pred == cid
                if m.any():
                    ov[m] = 0.5 * ov[m] + 0.5 * np.array(COLOURS[n])
            panels.append((p.stem[-9:], work, Image.fromarray(ov.astype(np.uint8)),
                           (f"{pct:.0f}% " + " ".join(rec["classes"])[:26]) if pct else "none"))
            bar.tick(f"{p.name}: {pct:.1f}% " + " ".join(rec["classes"]))

    (a.data / "eval_all.json").write_text(json.dumps(
        {"ckpt": str(a.ckpt), "photos": len(photos), "results": out}, indent=2), encoding="utf-8")

    # ---------------------------------------------------------------- report
    ok = [r for r in out if "garment_pct" in r]
    scored = [r for r in ok if "mask_iou" in r]
    print(f"\nran {len(ok)}/{len(photos)} photos")
    print(f"\nphotos where the model predicted each class (of {len(ok)}):")
    for n in GARMENT_ID:
        c = pred_counts.get(n, 0)
        print(f"  {n:<16}{c:>4}  {c/max(1,len(ok)):>5.0%}")

    if scored:
        ious = [r["mask_iou"] for r in scored]
        names = [r.get("name_acc") for r in scored if r.get("name_acc") is not None]
        print(f"\nSCORED on the {len(scored)} photos with human labels:")
        print(f"  mask IoU   median {np.median(ious):.3f}   mean {np.mean(ious):.3f}"
              f"   >=0.70 on {sum(1 for i in ious if i >= 0.7)}/{len(ious)}")
        if names:
            print(f"  name acc   median {np.median(names):.3f}")
        worst = sorted(scored, key=lambda r: r["mask_iou"])[:6]
        print("  weakest:")
        for r in worst:
            print(f"    {r['photo']:<18} IoU {r['mask_iou']:.2f}  "
                  f"{' '.join(r.get('classes', {}))}")

    unlab = [r for r in ok if not r["labelled"]]
    print(f"\nPLAUSIBILITY over all {len(ok)} (no labels needed):")
    flagged = [r for r in ok if r["flags"]]
    print(f"  {len(flagged)} flagged, {len(ok) - len(flagged)} clean")
    kinds: Counter = Counter()
    for r in flagged:
        kinds[r["flags"][0].split("(")[0].split(" -")[0].strip()] += 1
    for k, n in kinds.most_common():
        print(f"    {n:>4}  {k}")
    for r in flagged[:10]:
        print(f"    {r['photo']:<18} {'; '.join(r['flags'])}")

    # collapse check: does it predict everything as one class?
    print("\nCOLLAPSE CHECK - a model that predicts one class everywhere scores well on pixels and")
    print("is useless. Share of garment pixels per predicted class across all photos:")
    tot: Counter = Counter()
    for r in ok:
        for n, p in r.get("classes", {}).items():
            tot[n] += p
    s = sum(tot.values()) or 1.0
    for n in GARMENT_ID:
        print(f"    {n:<16}{tot.get(n, 0)/s:>7.1%}")

    if a.sheets and panels:
        per = a.sheets
        pages = (len(panels) + per - 1) // per
        for pg in range(pages):
            chunk = panels[pg * per:(pg + 1) * per]
            cols, cell = 8, a.cell
            ch = int(cell * chunk[0][1].size[1] / chunk[0][1].size[0])
            rown = (len(chunk) + cols - 1) // cols
            s2 = Image.new("RGB", (cols * cell, rown * (ch + 20) + 26), (250, 249, 246))
            d = ImageDraw.Draw(s2)
            d.text((5, 5), f"page {pg + 1}/{pages}  -  model garment prediction on every photo "
                           f"(red upper_clothes, orange dress, cyan skirt, purple pants)",
                   fill=(20, 20, 24))
            for i, (nm, orig, over, cap) in enumerate(chunk):
                x, y = (i % cols) * cell, (i // cols) * (ch + 20) + 24
                s2.paste(orig.resize((cell - 4, ch - 4)), (x + 2, y))
                s2.paste(over.resize((cell - 4, ch - 4)), (x + 2, y + ch - (ch - 4) // 2))
                d.text((x + 3, y - 11), f"{nm}  {cap[:22]}", fill=(50, 50, 56))
            sp = a.data / f"all_predictions_p{pg + 1}.png"
            s2.save(sp)
            print(f"  wrote {sp.name}  {s2.size[0]}x{s2.size[1]}")
    print(f"\nwrote {a.data/'eval_all.json'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())