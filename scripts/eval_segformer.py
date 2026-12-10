"""Is the fine-tune actually better than doing nothing? Measure the baseline on the same val split.

Without this the numbers are unreadable. The fine-tune reported garment mIoU 0.3335 after one epoch,
which on its own says nothing - it could be better than the stock checkpoint or worse. A fine-tune is
only a result when it is compared against the thing it replaced, on the same photos, with the same
metric.

The stock checkpoint is the honest baseline: SegFormer-B2 exactly as downloaded, scored on the same
12 validation photos against the same human labels. It already claims an `upper_clothes` class, so it
is not starting from nothing, and on this wardrobe it was measured covering faces, walls and a beach.

Usage:
    venv\\Scripts\\python.exe scripts\\eval_segformer.py
    venv\\Scripts\\python.exe scripts\\eval_segformer.py --ckpt checkpoints/segformer-finetune/best
    venv\\Scripts\\python.exe scripts\\eval_segformer.py --ckpt checkpoints/segformer-smoketest/best --split test
"""
from __future__ import annotations

import argparse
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
GARMENTS = ("upper_clothes", "dress", "skirt", "pants")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", type=Path, default=ROOT / "outputs" / "seg_dataset")
    ap.add_argument("--ckpt", type=Path, default=None, help="default: score the stock checkpoint")
    ap.add_argument("--split", default="val", choices=["val", "test", "train"])
    ap.add_argument("--size", type=int, default=384)
    ap.add_argument("--out", type=Path, default=None)
    a = ap.parse_args()

    import torch

    if not torch.cuda.is_available():
        raise SystemExit("no CUDA device")
    from PIL import Image
    from transformers import SegformerForSemanticSegmentation, SegformerImageProcessor

    dj = a.data / "dataset.json"
    sj = a.data / "split.json"
    if not dj.is_file():
        raise SystemExit(f"missing {dj}; run build_seg_dataset.py")
    data = json.loads(dj.read_text(encoding="utf-8"))
    split = json.loads(sj.read_text(encoding="utf-8"))
    rows = {r["photo"]: r for r in data["rows"]}
    names = {int(k): v for k, v in data["classes"].items()}
    gid = {n: int(i) for i, n in names.items()}
    garment_ids = [gid[g] for g in GARMENTS if g in gid]
    photos = [p for p in split[a.split] if p in rows]
    if not photos:
        raise SystemExit(f"split {a.split!r} has no photos present in dataset.json")

    src = str(a.ckpt) if a.ckpt else BASE
    label = a.ckpt.parent.parent.name if a.ckpt else "BASELINE (stock checkpoint, no fine-tune)"
    print(f"scoring  {label}")
    print(f"split    {a.split}: {len(photos)} photos")
    print(f"garments {', '.join(GARMENTS)} -> ids {garment_ids}")
    print(f"progress -> outputs/progress/runs.jsonl\n")

    proc = SegformerImageProcessor.from_pretrained(BASE)
    model = SegformerForSemanticSegmentation.from_pretrained(src).to("cuda").eval()

    n = len(names)
    conf = np.zeros((n, n), np.int64)
    with progress(f"evaluate {label}", total=len(photos)) as bar:
        for p in photos:
            r = rows[p]
            with Image.open(r["photo_path"]) as im:
                img = im.convert("RGB")
            lab = Image.open(r["label_path"]).convert("L")
            if lab.size != img.size:
                lab = lab.resize(img.size, Image.NEAREST)
            y = np.asarray(lab, np.int64)
            x = proc(images=img, return_tensors="pt").to("cuda")
            with torch.inference_mode(), torch.autocast("cuda", dtype=torch.float16):
                logits = model(**x).logits
            pred = torch.nn.functional.interpolate(
                logits.float(), size=y.shape, mode="bilinear", align_corners=False
            ).argmax(1)[0].cpu().numpy()
            k = (y >= 0) & (y < n) & (pred >= 0) & (pred < n)
            np.add.at(conf, (y[k].astype(np.int64), pred[k].astype(np.int64)), 1)
            bar.tick(f"{p}")

    def iou(c):
        inter = float(conf[c, c])
        union = float(conf[c, :].sum() + conf[:, c].sum()) - inter
        return inter / union if union else float("nan")

    acc = float(np.trace(conf)) / max(1, conf.sum())
    gvals = [iou(c) for c in garment_ids]
    gvals = [v for v in gvals if not np.isnan(v)]
    miou = float(np.mean(gvals)) if gvals else float("nan")

    print(f"\n{'class':<16}{'IoU':>8}{'support px':>14}")
    for c in garment_ids:
        v = iou(c)
        print(f"{names.get(c,'?'):<16}{'  n/a' if np.isnan(v) else f'{v:>7.3f}':>8}"
              f"{int(conf[c, :].sum()):>14,}")
    print(f"\ngarment mIoU  {miou:.4f}")
    print(f"pixel acc     {acc:.4f}   <- dominated by background; not the number to quote")

    res = {"model": label, "ckpt": str(a.ckpt) if a.ckpt else BASE, "split": a.split,
           "photos": len(photos),
           "garment_iou": {names.get(c, str(c)): (None if np.isnan(iou(c)) else round(iou(c), 4))
                           for c in garment_ids},
           "garment_miou": round(miou, 4), "pixel_acc": round(acc, 4)}
    out = a.out or (a.data / f"eval_{'baseline' if not a.ckpt else a.ckpt.parent.parent.name}"
                           f"_{a.split}.json")
    out.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(f"\nwrote {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())