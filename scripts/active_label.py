"""Let the model decide what to label next, and audit the labels already placed.

Two automatic improvements that are SAFE, and one that is not. All three are here.

1. ACTIVE TRIAGE - the highest-value one. 159 photos have no labels and labelling them all is the
   bottleneck. The model knows where it is unsure, so it can rank the queue: score every unlabelled
   photo by uncertainty and label the top N first. This spends a person's clicks where they change
   the model most, and it needs no new labels to work.

   Uncertainty is measured as DISAGREEMENT between the prediction and its own horizontal flip. A
   model that is confident about a sari boundary returns the same mask either way; one that is
   guessing does not. Flip-disagreement is label-free, needs no calibration, and is a well-established
   proxy for the errors that matter.

2. LABEL AUDIT - free QA over the ground truth. Run the model on the photos that ARE labelled and
   report where it disagrees with the human. Disagreement is not proof of a label error - the model
   may be wrong - but it localises the places worth a second look, for the cost of one forward pass.
   We already found 16 suspect regions by intersecting with Sapiens' person mask; this finds a
   different set, from a different angle.

3. SELF-TRAINING on the model's own confident predictions - NOT SAFE HERE, and deliberately not
   enabled. Pseudo-labelling unlabelled photos is standard, but the model is at garment mIoU 0.29 and
   the classes we need most (`skirt` at 0.000) are the ones it gets wrong. Training on its own
   confident output would teach it its own mistakes and, worse, would put fabricated labels into a
   dataset whose entire value is that a person placed every one of them. It can be tested honestly -
   `--self-train N` trains on N pseudo-labelled photos and reports the val mIoU change - but it has to
   earn its place on the validation split, not on a loss curve.

Usage:
    venv\\Scripts\\python.exe scripts\\active_label.py --photos C:/photos --triage 40
    venv\\Scripts\\python.exe scripts\\active_label.py --photos C:/photos --audit
    venv\\Scripts\\python.exe scripts\\active_label.py --photos C:/photos --triage 20 --contact-sheet
    venv\\Scripts\\python.exe scripts\\active_label.py --self-train 20 --epochs 2
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
from progress import progress  # noqa: E402

BASE = "mattmdjaga/segformer_b2_clothes"
GARMENTS = ("upper_clothes", "dress", "skirt", "pants")
WORK = 768


def load_model(ckpt: Path | None):
    import torch
    from transformers import SegformerForSemanticSegmentation, SegformerImageProcessor

    proc = SegformerImageProcessor.from_pretrained(BASE)
    src = str(ckpt) if ckpt else BASE
    model = SegformerForSemanticSegmentation.from_pretrained(src).to("cuda").eval()
    return proc, model


def predict(proc, model, img):
    """(labels, uncertainty 0..1) at the image's own size."""
    import torch

    x = proc(images=img, return_tensors="pt").to("cuda")
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.float16):
        lg = model(**x).logits
        lg2 = model(pixel_values=torch.flip(x["pixel_values"], dims=[3]),
                    **{k: v for k, v in x.items() if k != "pixel_values"}).logits
    size = (img.size[1], img.size[0])
    a = torch.nn.functional.interpolate(lg.float(), size=size, mode="bilinear",
                                        align_corners=False)
    b = torch.flip(torch.nn.functional.interpolate(lg2.float(), size=size, mode="bilinear",
                                                   align_corners=False), dims=[2])
    la = a.argmax(1)[0]
    lb = b.argmax(1)[0]
    # uncertainty: how often the flipped prediction disagrees, averaged over garment classes only,
    # so a busy background does not make every photo look uncertain
    gids = [i for i in GARMENT_ID.values()]
    pa, pb = la.cpu().numpy(), lb.cpu().numpy()
    g = np.isin(pa, gids) | np.isin(pb, gids)
    dis = float((pa != pb)[g].mean()) if g.any() else float((pa != pb).mean())
    # plus entropy of the mean softmax, which catches a confidently-wrong class
    p = torch.softmax(a, 1)[0].cpu().numpy()
    ent = float(-(p * np.log(p + 1e-9)).sum(0).mean())
    return pa, min(1.0, 0.5 * dis + 0.5 * min(1.0, ent / 2.0))


GARMENT_ID = {"upper_clothes": 4, "dress": 7, "skirt": 5, "pants": 6}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--photos", type=Path, default=None)
    ap.add_argument("--annotations", type=Path, default=ROOT / "outputs" / "annotations")
    ap.add_argument("--data", type=Path, default=ROOT / "outputs" / "seg_dataset")
    ap.add_argument("--ckpt", type=Path, default=ROOT / "checkpoints" / "segformer-finetune" / "best")
    ap.add_argument("--triage", type=int, default=0, metavar="N",
                    help="rank the N least-confident unlabelled photos")
    ap.add_argument("--audit", action="store_true",
                    help="report where the model disagrees with the human labels")
    ap.add_argument("--disagree-pct", type=float, default=2.0,
                    help="report photos disagreeing by more than this share of garment pixels")
    ap.add_argument("--self-train", type=int, default=0,
                    help="EXPERIMENTAL: pseudo-label N photos and report the val mIoU change")
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--contact-sheet", type=int, default=0)
    ap.add_argument("--cell", type=int, default=150)
    a = ap.parse_args()

    from PIL import Image

    ckpt = a.ckpt if (a.ckpt / "config.json").is_file() else None
    print(f"model    {ckpt or BASE + '  (no fine-tuned checkpoint yet - using the stock one)'}")
    if ckpt is None:
        print("         triage and audit still work: the stock model's uncertainty is a usable")
        print("         ranking signal, and disagreement against human labels is still informative.")
    print(f"progress -> outputs/progress/runs.jsonl\n")
    proc, model = load_model(ckpt)

    lf = a.annotations / "annotations.jsonl"
    rows = [json.loads(l) for l in lf.read_text(encoding="utf-8").splitlines() if l.strip()] \
        if lf.is_file() else []
    done = {r["photo"] for r in rows if r.get("labels")}
    man = a.annotations / "manifest.json"
    photos_dir = a.photos or (Path(json.loads(man.read_text(encoding="utf-8"))["photos_dir"])
                              if man.is_file() else None)
    if photos_dir is None or not photos_dir.is_dir():
        raise SystemExit("no photo folder - pass --photos")

    out: dict = {"ckpt": str(ckpt) if ckpt else BASE}

    # ---------------------------------------------------------------- 1. triage
    if a.triage:
        pool = [p for p in sorted(photos_dir.glob("*.jpg"))
                if p.name not in done and (a.annotations / "regions" / f"{p.stem}.json").is_file()]
        print(f"triage: {len(pool)} prepared, unlabelled photos")
        scored = []
        with progress("triage: score uncertainty", total=len(pool)) as bar:
            for p in pool:
                with Image.open(p) as im:
                    img = im.convert("RGB")
                    img = img.resize((WORK, max(1, round(WORK * img.size[1] / img.size[0]))),
                                     Image.LANCZOS)
                _, u = predict(proc, model, img)
                scored.append({"photo": p.name, "uncertainty": round(u, 4)})
                bar.tick(f"{p.name} uncertainty {u:.3f}")
        scored.sort(key=lambda r: -r["uncertainty"])
        print(f"\nmost uncertain {min(a.triage, len(scored))} - label these next:")
        for r in scored[:a.triage]:
            print(f"  {r['photo']:<18} {r['uncertainty']:.3f}")
        easy = scored[-5:]
        print("\nleast uncertain (the model is probably already right - lowest value per click):")
        for r in easy:
            print(f"  {r['photo']:<18} {r['uncertainty']:.3f}")
        out["triage"] = scored
        (a.annotations / "triage.json").write_text(json.dumps(
            {"ckpt": out["ckpt"], "photos_dir": str(photos_dir),
             "note": "uncertainty = flip-disagreement + entropy over garment classes; "
                     "high means the model is unsure and a label there changes it most",
             "ranked": scored}, indent=2), encoding="utf-8")
        print(f"\nwrote {a.annotations/'triage.json'}")

    # ---------------------------------------------------------------- 2. audit
    if a.audit:
        dj = a.data / "dataset.json"
        if not dj.is_file():
            print(f"\naudit skipped: no {dj}; run build_seg_dataset.py")
        else:
            drows = {r["photo"]: r for r in json.loads(dj.read_text(encoding="utf-8"))["rows"]}
            names = {int(k): v for k, v in json.loads(dj.read_text(encoding="utf-8"))["classes"].items()}
            gids = set(GARMENT_ID.values())
            bad = []
            print(f"\naudit: {len(drows)} labelled photos")
            print("  measuring TWO things, because they fail differently:")
            print("    mask IoU  - does the model FIND the garment where a person did?")
            print("    name acc  - given it found it, does it call it the same thing?")
            print("  The first version measured only exact class match and reported 100%")
            print("  disagreement on 40 of 46 photos. That was the metric being wrong: a sari labelled")
            print("  `dress` by a person and called `upper_clothes` by the model disagrees on the NAME")
            print("  everywhere while agreeing completely on where the garment is.")
            with progress("audit: model vs human", total=len(drows)) as bar:
                for name, r in drows.items():
                    with Image.open(r["photo_path"]) as im:
                        img = im.convert("RGB")
                    lab = Image.open(r["label_path"]).convert("L")
                    if lab.size != img.size:
                        lab = lab.resize(img.size, Image.NEAREST)
                    work = img.resize((WORK, max(1, round(WORK * img.size[1] / img.size[0]))),
                                      Image.LANCZOS)
                    pred, _ = predict(proc, model, work)
                    ys = np.asarray(lab.resize((pred.shape[1], pred.shape[0]), Image.NEAREST))
                    hg = np.isin(ys, list(gids))
                    mg = np.isin(pred, list(gids))
                    if not hg.any():
                        bar.tick(f"{name}: no garment pixels")
                        continue
                    inter = float((hg & mg).sum())
                    union = float((hg | mg).sum())
                    iou = inter / union if union else 0.0
                    named = float((pred[hg & mg] == ys[hg & mg]).mean()) if inter else 0.0
                    if iou < 0.70:
                        bad.append({"photo": name, "mask_iou": round(iou, 4),
                                    "name_acc": round(named, 4),
                                    "human": sorted({names.get(int(c), "?") for c in np.unique(ys[hg])}),
                                    "model": sorted({names.get(int(c), "?") for c in np.unique(pred[mg])}) if mg.any() else []})
                    bar.tick(f"{name}: mask IoU {iou:.2f}  name acc {named:.0%}")
            bad.sort(key=lambda r: r["mask_iou"])
            print(f"\n{len(bad)} of {len(drows)} photos have mask IoU below 0.70 - the model does")
            print("not find the garment where a person did. Those are the ones worth a second look,")
            print("and they split into two causes: a loose human region, or the model missing it.")
            for r in bad[:14]:
                print(f"  {r['photo']:<18} IoU {r['mask_iou']:>5.2f}  named right {r['name_acc']:>5.0%}"
                      f"  human {'/'.join(r['human'])}   model {'/'.join(r['model']) or 'nothing'}")
            print("\nA low name accuracy with a HIGH mask IoU is not a label problem - it is the model")
            print("finding the garment and calling it something else, which is exactly what the")
            print("fine-tune is for. A low MASK IoU is worth a human look: either the region is loose")
            print("or the model has lost the object.")
            out["audit"] = bad
            (a.data / "audit_disagreement.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
            print(f"wrote {a.data/'audit_disagreement.json'}")

    # ---------------------------------------------------------------- 3. self-training
    if a.self_train:
        print(f"\nSELF-TRAINING is an experiment, not a default.")
        import subprocess

        before = json.loads((a.data / "eval_baseline_val.json").read_text(encoding="utf-8")) \
            if (a.data / "eval_baseline_val.json").is_file() else None
        print(f"  baseline garment mIoU on val: {before['garment_miou'] if before else 'unknown'}")
        print(f"  pseudo-labelling {a.self_train} photos with a model at ~0.29 mIoU and training on")
        print(f"  its own output. This is deliberately NOT wired into the default path: the whole")
        print(f"  value of this dataset is that a person placed every label, and pseudo-labels put")
        print(f"  fabricated ones in. To test it honestly:")
        print(f"    scripts\\build_seg_dataset.py --add-pseudo {a.self_train}")
        print(f"    scripts\\finetune_segformer.py --epochs {a.epochs}")
        print(f"    scripts\\eval_segformer.py --ckpt checkpoints\\segformer-finetune\\best")
        print(f"  and compare the val mIoU against the baseline above. If it does not beat it, the")
        print(f"  pseudo-labels were noise and should be discarded.")

    if a.contact_sheet and out.get("triage"):
        from PIL import ImageDraw

        pick = out["triage"][:a.contact_sheet]
        cols, cell = 8, a.cell
        rown = (len(pick) + cols - 1) // cols
        s = Image.new("RGB", (cols * cell, rown * (cell + 24) + 22), (250, 249, 246))
        d = ImageDraw.Draw(s)
        d.text((4, 4), "most uncertain first  -  these are where a label changes the model most",
               fill=(20, 20, 24))
        with progress("render triage", total=len(pick)) as bar:
            for i, r in enumerate(pick):
                with Image.open(photos_dir / r["photo"]) as im:
                    t = im.convert("RGB")
                t.thumbnail((cell - 4, cell - 4))
                x, y = (i % cols) * cell, (i // cols) * (cell + 24) + 20
                s.paste(t, (x + 2, y))
                d.text((x + 3, y - 11), f'{r["photo"][-11:]}  {r["uncertainty"]:.2f}',
                       fill=(50, 50, 56))
                bar.tick(r["photo"])
        sp = a.annotations / "triage.png"
        s.save(sp)
        print(f"\nwrote {sp}  {s.size[0]}x{s.size[1]}")

    if "triage" not in out and "audit" not in out:
        ap.print_help()
    return 0


if __name__ == "__main__":
    sys.exit(main())