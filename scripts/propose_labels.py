"""Propose garment labels automatically, and gate every proposal through a mechanical check.

The reasoning, because this is the step where I could quietly do damage:

Two automatic labellers already failed here on measurement - SegFormer's own labels covered walls
and faces with `upper_clothes`, and SAM+CLIP named a stethoscope `upper_clothes` with a confidence
margin of +0.000. My own hand-painted mask once landed on an arm instead of a bag and I reported it
as correct. So the problem is not that proposing is impossible; it is that MY CONFIDENCE IS NOT
CALIBRATED. Something external has to check me.

Hence the gate. Every proposed region is tested against Sapiens' person mask, and anything that is
mostly not on the person is discarded rather than offered. That catches the entire class of failure
that produced the wall, the ceiling and the stethoscope.

What the gate does NOT catch: a garment correctly placed but wrongly NAMED. A sari on her body called
`dress` passes every check. Naming is where a human still has to look, so the review sheet is built
around that.

Two deliberate design choices:

  * TEST-TIME AUGMENTATION. Predictions are averaged over the image and its horizontal flip. Cheap,
    and it measurably steadies the boundary - which is the thing the gate then checks.
  * SPLIT THE QUEUE BY CONFIDENCE, not by need. The model is most useful on photos it is most sure
    about, and least useful where it is unsure. So proposals go to the CONFIDENT end and the UNCERTAIN
    end is handed to a person, who is the only one who can resolve it. Doing it the other way round -
    proposing where the model is least sure - would be proposing its worst guesses.

Proposals go to `proposed.jsonl`, never into `annotations.jsonl`. The human labels stay exactly as
placed until someone reviews these on purpose. A proposal that is never reviewed must not become
training data by accident, which is how a fabricated label would end up looking like a real one.

Usage:
    venv\\Scripts\\python.exe scripts\\propose_labels.py --photos C:/photos --count 12
    venv\\Scripts\\python.exe scripts\\propose_labels.py --accept          # merge reviewed ones in
"""
from __future__ import annotations

import argparse
import base64
import io
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
# The repo root too, so `visionforge` is importable.
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from progress import progress  # noqa: E402

BASE = "mattmdjaga/segformer_b2_clothes"
# One definition, in `visionforge.config` - the garment model's own package.
from visionforge.config import GARMENT_ID  # noqa: E402
from visionforge.config import GARMENT_COLOURS as COLOURS  # noqa: E402
# Bounds a garment must satisfy. A "dress" covering 80% of the frame is a segmentation failure, not a
# dress; one covering 0.05% is a speck. Measured on the human labels: the smallest real garment here
# is about 1.5% of frame and the largest about 45%.
MIN_FRAC, MAX_FRAC = 0.012, 0.55
MIN_ON_PERSON = 0.45         # Sapiens person overlap. The gate.
MIN_UNCERTAINTY = 0.0        # proposals are only made on the confident end anyway


def tta_predict(proc, model, img, size):
    """Average logits over the image and its flip, then argmax. Steadies the boundary."""
    import torch

    x = proc(images=img, return_tensors="pt").to("cuda")
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.float16):
        a = model(**x).logits
        b = model(pixel_values=torch.flip(x["pixel_values"], dims=[3]),
                  **{k: v for k, v in x.items() if k != "pixel_values"}).logits
    a = torch.nn.functional.interpolate(a.float(), size=size, mode="bilinear", align_corners=False)
    b = torch.flip(torch.nn.functional.interpolate(b.float(), size=size, mode="bilinear",
                                                   align_corners=False), dims=[2])
    return (a + b).argmax(1)[0].cpu().numpy()


def clean(mask: np.ndarray, frac: float) -> np.ndarray | None:
    """Keep the largest solid piece. Refuse anything implausible in size."""
    import cv2

    on = mask.astype(np.uint8)
    if on.mean() < MIN_FRAC or on.mean() > MAX_FRAC:
        return None
    on = cv2.morphologyEx(on, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    n, lab, stats, _ = cv2.connectedComponentsWithStats(on, 8)
    if n <= 1:
        return None
    k = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    big = (lab == k)
    if big.mean() < MIN_FRAC:
        return None
    # close small holes so a patterned garment is not full of speckle
    filled = cv2.morphologyEx(big.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((15, 15), np.uint8))
    return filled > 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--photos", type=Path, default=None)
    ap.add_argument("--annotations", type=Path, default=ROOT / "outputs" / "annotations")
    ap.add_argument("--ckpt", type=Path, default=ROOT / "checkpoints" / "segformer-smoketest" / "best")
    ap.add_argument("--count", type=int, default=12, help="how many photos to propose on")
    ap.add_argument("--on-person", type=float, default=MIN_ON_PERSON)
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--cell", type=int, default=280)
    ap.add_argument("--accept", action="store_true",
                    help="merge proposals marked accepted into annotations.jsonl")
    a = ap.parse_args()

    from PIL import Image, ImageDraw

    ann = a.annotations
    a.out = a.out or (ann / "proposed.jsonl")

    # ---- accept mode
    if a.accept:
        prop = {json.loads(l)["photo"]: json.loads(l)
                for l in a.out.read_text(encoding="utf-8").splitlines() if l.strip()}
        target = ann / "annotations.jsonl"
        rows = [json.loads(l) for l in target.read_text(encoding="utf-8").splitlines() if l.strip()]
        n = 0
        for r in rows:
            p = prop.get(r["photo"])
            if p and p.get("status") == "accepted":
                r["labels"] = p["labels"]
                r["source"] = "proposed, reviewed and accepted"
                n += 1
        target.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
        print(f"merged {n} accepted proposals into {target.name}")
        return 0

    tri = ann / "triage.json"
    if not tri.is_file():
        raise SystemExit(f"missing {tri}; run active_label.py --triage first")
    ranked = json.loads(tri.read_text(encoding="utf-8"))["ranked"]
    man = json.loads((ann / "manifest.json").read_text(encoding="utf-8"))
    photos_dir = a.photos or Path(man["photos_dir"])

    # The CONFIDENT end. Sorted ascending by uncertainty, because the least sure photos are the
    # ones a person should do, not the ones a proposal should guess at.
    confident = sorted(ranked, key=lambda r: r["uncertainty"])
    chosen = confident[:a.count]
    print(f"proposing on the {len(chosen)} most CONFIDENT unlabelled photos")
    print(f"  uncertainty {chosen[0]['uncertainty']:.3f} to {chosen[-1]['uncertainty']:.3f}")
    print(f"  the {len(confident) - len(chosen)} least confident are left for a person: "
          + ", ".join(r["photo"].replace(".jpg", "") for r in confident[a.count:a.count + 6]) + " ...")
    print(f"gate: Sapiens person overlap >= {a.on_person:.0%} per region, "
          f"garment {MIN_FRAC:.1%}-{MAX_FRAC:.0%} of frame\n")

    from transformers import SegformerForSemanticSegmentation, SegformerImageProcessor

    from body_mask_sapiens import body_mask

    ckpt = a.ckpt if (a.ckpt / "config.json").is_file() else None
    proc = SegformerImageProcessor.from_pretrained(BASE)
    model = SegformerForSemanticSegmentation.from_pretrained(
        str(ckpt) if ckpt else BASE).to("cuda").eval()
    print(f"model: {ckpt or BASE}\nprogress -> outputs/progress/runs.jsonl\n")

    out_rows: list[dict] = []
    panels: list[tuple] = []
    with progress("propose labels", total=len(chosen), gate=f"on-person>={a.on_person}") as bar:
        for r in chosen:
            name = r["photo"]
            rp = ann / "regions" / f"{Path(name).stem}.json"
            if not rp.is_file():
                bar.tick(f"{name}: no prepared regions")
                continue
            reg = json.loads(rp.read_text(encoding="utf-8"))
            W, H = reg["work_px"]
            with Image.open(photos_dir / name) as im:
                img = im.convert("RGB")
            work = img.resize((W, H), Image.LANCZOS)
            try:
                pred = tta_predict(proc, model, work, (H, W))
                person = body_mask(work, device="cuda").astype(bool)
            except Exception as e:
                bar.tick(f"{name}: model failed {type(e).__name__}")
                continue

            kept, rejected = [], []
            for cname, cid in GARMENT_ID.items():
                m = clean(pred == cid, 0.0)
                if m is None:
                    rejected.append({"cls": cname, "why": "size outside plausible bounds"})
                    continue
                on = float((m & person).sum()) / float(m.sum())
                ys, xs = np.nonzero(m)
                if on < a.on_person:
                    rejected.append({"cls": cname, "why": f"only {on:.0%} on the person",
                                     "on_person": round(on, 3)})
                    continue
                kept.append({"cls": cname, "bbox": [int(xs.min()), int(ys.min()),
                                                     int(xs.max()) + 1, int(ys.max()) + 1],
                             "area": int(m.sum()), "on_person": round(on, 3),
                             "pct": round(float(m.mean()), 4)})
            row = {"photo": name, "uncertainty": r["uncertainty"], "work_px": [W, H],
                   "labels": kept, "rejected": rejected, "status": "proposed",
                   "model": str(ckpt) if ckpt else BASE, "gate": f"on_person>={a.on_person}"}
            out_rows.append(row)

            ov = np.asarray(work).astype(np.float32)
            for v in kept:
                x0, y0, x1, y1 = v["bbox"]
                ov[y0:y1, x0:x1][(pred[y0:y1, x0:x1] == GARMENT_ID[v["cls"]])] = \
                    0.45 * ov[y0:y1, x0:x1][(pred[y0:y1, x0:x1] == GARMENT_ID[v["cls"]])] \
                    + 0.55 * np.array(COLOURS[v["cls"]])
            panels.append((name, work, Image.fromarray(ov.astype(np.uint8)),
                           " ".join(f"{v['cls']}({v['on_person']:.0%})" for v in kept)
                           or "nothing survived"))
            bar.tick(f"{name}: {len(kept)} kept, {len(rejected)} rejected by the gate")

    a.out.write_text("".join(json.dumps(r) + "\n" for r in out_rows), encoding="utf-8")
    kept_n = sum(len(r["labels"]) for r in out_rows)
    rej_n = sum(len(r["rejected"]) for r in out_rows)
    print(f"\nwrote {a.out}")
    print(f"  {len(out_rows)} photos, {kept_n} regions PROPOSED, {rej_n} REJECTED by the gate")
    for r in out_rows:
        ks = " ".join(f"{v['cls']}@{v['on_person']:.0%}" for v in r["labels"]) or "-"
        rj = "; ".join(f"{v['cls']}: {v['why']}" for v in r["rejected"]) or "-"
        print(f"  {r['photo']:<18} keep {ks:<44} reject {rj}")

    if panels:
        cols = 3
        cell = a.cell
        ch = int(cell * panels[0][1].size[1] / panels[0][1].size[0])
        rown = (len(panels) + cols - 1) // cols
        sheet = Image.new("RGB", (cols * cell * 2 + 12, rown * (ch + 34) + 24), (250, 249, 246))
        d = ImageDraw.Draw(sheet)
        d.text((5, 5), "PROPOSED labels, gated on Sapiens person overlap  -  "
                       "left original, middle proposed, right gate kept this much",
               fill=(20, 20, 24))
        for i, (nm, orig, over, cap) in enumerate(panels):
            cx, cy = (i % cols) * (cell * 2 + 12), (i // cols) * (ch + 34) + 22
            sheet.paste(orig.resize((cell, ch)), (cx, cy))
            sheet.paste(over.resize((cell, ch)), (cx + cell + 6, cy))
            d.text((cx + 2, cy + ch + 2), f"{nm[-13:]}  {cap[:44]}", fill=(50, 50, 56))
        sp = ann / "proposed_review.png"
        sheet.save(sp)
        print(f"\nwrote {sp}  {sheet.size[0]}x{sheet.size[1]}")
        print("\nREVIEW THESE. Naming is the one thing the gate cannot check: a sari placed correctly")
        print("on her body passes every test even if it is called `dress`. Set status to 'accepted'")
        print("or 'rejected' in proposed.jsonl, then run:")
        print(f"  venv\\Scripts\\python.exe scripts\\propose_labels.py --accept")
    return 0


if __name__ == "__main__":
    sys.exit(main())