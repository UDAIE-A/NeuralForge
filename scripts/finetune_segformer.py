"""Fine-tune SegFormer-B2 on the human garment labels.

The last piece between the annotations and a model that reads this wardrobe. Everything upstream is
built and measured:

  * SegFormer's own garment labels on this wardrobe are unusable - on 205 photos `upper_clothes`
    covered faces, walls and a beach, and `pants` fired on sleeves, boots and necklaces.
  * Both automatic replacements failed too, on measurements: SAM+CLIP named a stethoscope
    `upper_clothes` with a confidence margin of +0.000, and its garment margins sat BELOW background
    margins, so the filter that was supposed to catch those mistakes would have deleted the good
    labels instead.
  * So the labels are human: scripts/annotate_garments.py, audited against Sapiens' person mask.

Why SegFormer-B2 and not something newer: it is the checkpoint already in checkpoints/, it is small
enough to fine-tune on one 12 GB card, and the failure is its LABEL MAP, not its architecture. A
better general model does not know what a lehenga is either.

What this script refuses to do:
  * train when the class coverage cannot support it (reads report.json from build_seg_dataset.py)
  * report a single accuracy number. Per-class IoU is printed every epoch, because a model that has
    learned to say "dress" on everything scores 56% pixel accuracy here and is useless.
  * silently continue on a CUDA failure, which is how the shortlist got destroyed earlier.

Usage:
    venv\\Scripts\\python.exe scripts\\finetune_segformer.py                    # train
    venv\\Scripts\\python.exe scripts\\finetune_segformer.py --epochs 6 --lr 5e-5
    venv\\Scripts\\python.exe scripts\\finetune_segformer.py --eval-only        # score a checkpoint
    venv\\Scripts\\python.exe scripts\\finetune_segformer.py --allow-skewed     # override the gate
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
# The repo root too, so `visionforge` is importable.
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from progress import progress  # noqa: E402

BASE_MODEL = "mattmdjaga/segformer_b2_clothes"
OUT = ROOT / "checkpoints" / "segformer-finetune"
# 18, matching the checkpoint's own id2label (0..17) and change_clothes.LABELS exactly.
#
# This was 19 in the first draft, on the belief that the repo had a `neck` class at 18. It does not.
# `change_clothes.SKIN = 18` is a neck/chest class from refine_masks' own label set, a different mask
# source - SegFormer never emits it. Loading with num_labels=19 reinitialises the whole classifier
# head and raises RuntimeError on the size mismatch, which is how the mistake surfaced.
#
# Matching 18 also means the encoder and every other head load from the checkpoint, and only the
# four garment outputs are being taught something new. That is the cheap version of this fine-tune:
# a head reinitialised wholesale throws away what the model knew about the fourteen classes we are
# keeping.
NUM_CLASSES = 18
# The four classes this project set out to fix. Metrics are reported over these separately, because
# a per-pixel average over 18 classes is dominated by background and moves very little.
GARMENTS = ("upper_clothes", "dress", "skirt", "pants")


def load_split(ds_dir: Path) -> tuple[dict, dict, dict]:
    dj = ds_dir / "dataset.json"
    sj = ds_dir / "split.json"
    if not dj.is_file() or not sj.is_file():
        raise SystemExit(f"missing {dj} or {sj}\nrun scripts\\build_seg_dataset.py first")
    data = json.loads(dj.read_text(encoding="utf-8"))
    split = json.loads(sj.read_text(encoding="utf-8"))
    names = {int(k): v for k, v in data["classes"].items()}
    # Key by the store-qualified `id`, falling back to the photo name for older datasets. Keying by
    # bare photo name silently merged rows from different subjects, because subject 1 and subject 3
    # both have a photo_0009.jpg.
    rows = {r.get("id") or r["photo"]: r for r in data["rows"]}
    if len(rows) != len(data["rows"]):
        raise SystemExit(f"dataset.json has {len(data['rows'])} rows but only {len(rows)} unique "
                         f"ids - photo names collide across subjects and the split cannot be trusted")
    for part in ("train", "val", "test"):
        missing = [k for k in (split.get(part) or []) if k not in rows]
        if missing:
            raise SystemExit(f"split.json {part} references unknown ids: {missing[:5]}")
    return rows, split, names


def gate(ds_dir: Path, allow: bool) -> dict:
    """Refuse to train on coverage that cannot support the four garment classes."""
    rp = ds_dir / "report.json"
    if not rp.is_file():
        if not allow:
            raise SystemExit(f"missing {rp}; run build_seg_dataset.py, or pass --allow-skewed")
        return {}
    rep = json.loads(rp.read_text(encoding="utf-8"))
    bad = {c: n for c, n in rep.get("photos_per_class", {}).items() if n < 3}
    if bad and not allow:
        print(f"\nREFUSING TO TRAIN. photos per class: {rep.get('photos_per_class')}")
        print(f"  too few: {', '.join(f'{k} ({v})' for k, v in bad.items())}")
        print("  A class with almost no examples is learned as 'never predict this', which is a model")
        print("  that looks trained and is wrong. Label more photos, or --allow-skewed to proceed and")
        print("  accept that class will not be learned.")
        raise SystemExit(1)
    if bad:
        print(f"  --allow-skewed: proceeding with thin classes {bad}")
    return rep


class Confusion:
    """Per-class confusion, so IoU is computed from counts rather than averaged over pixels."""

    def __init__(self, n: int = 18):
        self.m = np.zeros((n, n), np.int64)

    def add(self, truth: np.ndarray, pred: np.ndarray) -> None:
        k = (truth >= 0) & (truth < self.m.shape[0]) & (pred >= 0) & (pred < self.m.shape[1])
        if k.any():
            np.add.at(self.m, (truth[k].astype(np.int64), pred[k].astype(np.int64)), 1)

    def iou(self, c: int) -> float:
        inter = float(self.m[c, c])
        union = float(self.m[c, :].sum() + self.m[:, c].sum()) - inter
        return inter / union if union else float("nan")

    def report(self, names: dict[int, str], only=None) -> dict:
        rows = []
        ids = sorted(only) if only else [c for c in range(self.m.shape[0]) if self.m[c].sum() > 0]
        vals = []
        for c in ids:
            v = self.iou(c)
            if not np.isnan(v):
                vals.append(v)
            rows.append({"id": c, "name": names.get(c, str(c)),
                         "iou": None if np.isnan(v) else round(v, 4),
                         "support": int(self.m[c, :].sum())})
        miou = float(np.mean(vals)) if vals else float("nan")
        return {"per_class": rows, "miou": None if np.isnan(miou) else round(miou, 4),
                "pixel_acc": round(float(np.trace(self.m)) / max(1, self.m.sum()), 4)}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", type=Path, default=ROOT / "outputs" / "seg_dataset")
    ap.add_argument("--epochs", type=int, default=8)
    ap.add_argument("--lr", type=float, default=5e-5)
    ap.add_argument("--batch", type=int, default=2)
    ap.add_argument("--weight-decay", type=float, default=0.01)
    ap.add_argument("--size", type=int, default=384,
                    help="training crop; the labels are at ~1024 longest side")
    ap.add_argument("--eval-only", action="store_true")
    ap.add_argument("--eval-ckpt", default="",
                    help="score this checkpoint instead of <out>/best. For a fair 'before', point "
                         "it at the stock parser: a previous fine-tune trained on the very photos "
                         "this split calls test, so its score there is memorisation, not skill")
    ap.add_argument("--patience", type=int, default=3,
                    help="stop after this many epochs without a val mIoU improvement. The last run "
                         "overfit from epoch 4 on, so 0 means train all --epochs")
    ap.add_argument("--allow-skewed", action="store_true")
    ap.add_argument("--out", type=Path, default=OUT)
    a = ap.parse_args()

    import torch
    if not torch.cuda.is_available():
        raise SystemExit("no CUDA device. If nvidia-smi reports 'GPU is lost', the machine needs a "
                         "reboot - that state does not recover on its own.")
    rep = gate(a.data, a.allow_skewed)
    rows, split, names = load_split(a.data)
    gid = {n: int(i) for i, n in names.items()}
    garment_ids = {gid[g] for g in GARMENTS if g in gid}
    for part in ("train", "val"):
        if not split.get(part):
            raise SystemExit(f"split.json has no {part!r} photos")
    print(f"device      {torch.cuda.get_device_name(0)}")
    print(f"train/val   {len(split['train'])}/{len(split['val'])} photos"
          f"{'  test ' + str(len(split['test'])) if split.get('test') else ''}")
    print(f"classes     {len(names)}; garment ids {sorted(garment_ids)}")
    print(f"output      {a.out}")
    print(f"progress    -> outputs/progress/runs.jsonl\n")

    from PIL import Image
    from transformers import SegformerForSemanticSegmentation, SegformerImageProcessor

    proc = SegformerImageProcessor.from_pretrained(BASE_MODEL)
    # NUM_CLASSES is derived from the checkpoint, not trusted from the dataset. The dataset's class
    # map once carried a `neck` entry that SegFormer cannot emit, and hardcoding 19 to match it
    # reinitialised the whole classifier head and raised on the size mismatch. Deriving it here means
    # a wrong dataset cannot silently change the model's output layer.
    import transformers

    base_cfg = transformers.SegformerConfig.from_pretrained(BASE_MODEL)
    n_base = len(base_cfg.id2label) if base_cfg.id2label else NUM_CLASSES
    if n_base != NUM_CLASSES:
        print(f"  note: checkpoint declares {n_base} classes, module says {NUM_CLASSES}; "
              f"using the checkpoint's")
    n_classes = n_base          # a local, so the module constant stays a documented default
    model = SegformerForSemanticSegmentation.from_pretrained(BASE_MODEL, num_labels=n_classes)
    model.to("cuda")

    def load(photo: str):
        r = rows[photo]
        with Image.open(r["photo_path"]) as im:
            img = im.convert("RGB")
        lab = Image.open(r["label_path"]).convert("L")
        if lab.size != img.size:
            lab = lab.resize(img.size, Image.NEAREST)
        return img, np.asarray(lab, np.int64)

    # Class weights from the TRAIN split only. Using the val split to weight would leak it.
    cnt = Counter()
    for p in split["train"]:
        _, l = load(p)
        for c, n in zip(*np.unique(l, return_counts=True)):
            cnt[int(c)] += int(n)
    total = sum(cnt.values())
    w = np.ones(n_classes, np.float32)
    for c, n in cnt.items():
        w[c] = float(np.sqrt(total / max(1, n)))       # sqrt, not inverse: full inverse gives a
    w = np.clip(w, 1.0, 8.0)                          # 0.1%-of-frame classes a 500x weight
    crit = torch.nn.CrossEntropyLoss(weight=torch.tensor(w).cuda(), ignore_index=255)
    print("class weights (train split): "
          + " ".join(f"{names.get(c,'?')[:9]}={w[c]:.1f}" for c in sorted(cnt)))
    print("  unweighted pixels: "
          + " ".join(f"{names.get(c,'?')[:9]}={100*n/total:.1f}%"
                     for c, n in sorted(cnt.items(), key=lambda kv: -kv[1])[:6]))

    if a.eval_only:
        ck = a.eval_ckpt or (a.out / "best")
        if not (Path(ck) / "config.json").is_file():
            raise SystemExit(f"no model at {ck}")
        if a.eval_ckpt:
            # Scoring an ARBITRARY checkpoint, not this run's output. This exists because comparing
            # two fine-tunes on one split is usually meaningless: whichever one trained on those
            # photos wins, and it wins by having memorised them. Only the stock parser is a fair
            # "before", because it trained on none of this data.
            print(f"evaluating {ck} (NOT {a.out/'best'})")
        model = SegformerForSemanticSegmentation.from_pretrained(str(ck)).to("cuda")
        model.eval()

    def evaluate(part: str = "val") -> dict:
        model.eval()
        c = Confusion()
        with torch.inference_mode():
            for p in split.get(part) or []:
                img, lab = load(p)
                x = proc(images=img, return_tensors="pt").to("cuda")
                with torch.autocast("cuda", dtype=torch.float16):
                    logits = model(**x).logits
                pred = torch.nn.functional.interpolate(
                    logits.float(), size=lab.shape, mode="bilinear", align_corners=False
                ).argmax(1)[0].cpu().numpy()
                c.add(lab, pred)
        model.train()
        return c.report(names, garment_ids)

    if not a.eval_only:
        opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=a.weight_decay)
        best = -1.0
        best_ep = 0
        stale = 0
        steps = a.epochs * max(1, len(split["train"]))
        sched = torch.optim.lr_scheduler.OneCycleLR(
            opt, max_lr=a.lr, total_steps=max(1, steps), pct_start=0.3)
        step = 0
        history = []
        with progress("finetune segformer", total=steps,
                      train=len(split["train"]), val=len(split["val"]),
                      epochs=a.epochs, lr=a.lr) as bar:
            for ep in range(a.epochs):
                model.train()
                order = list(split["train"])
                np.random.default_rng(ep).shuffle(order)
                run = 0.0
                for photo in order:
                    img, lab = load(photo)
                    if (img.size[1], img.size[0]) != (a.size, a.size):
                        img = img.resize((a.size, a.size))
                        lab = np.asarray(Image.fromarray(lab.astype(np.uint8))
                                         .resize((a.size, a.size), Image.NEAREST), np.int64)
                    x = proc(images=img, return_tensors="pt").to("cuda")
                    y = torch.tensor(lab, device="cuda").long().unsqueeze(0)
                    with torch.autocast("cuda", dtype=torch.float16):
                        logits = model(**x).logits
                    logits = torch.nn.functional.interpolate(
                        logits.float(), size=y.shape[-2:], mode="bilinear", align_corners=False)
                    loss = crit(logits, y)
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    opt.step()
                    sched.step()
                    opt.zero_grad(set_to_none=True)
                    run += float(loss)
                    step += 1
                    bar.set(f"epoch {ep + 1}/{a.epochs}  {photo}  loss {float(loss):.4f}  "
                            f"({run / (step - steps * ep // a.epochs + 1):.4f} avg)")
                    bar.tick()
                m = evaluate()
                history.append({"epoch": ep + 1, "loss": run / max(1, len(order)), **m})
                print(f"\nepoch {ep + 1}/{a.epochs}  loss {run / max(1, len(order)):.4f}  "
                      f"garment mIoU {m['miou']}  pixel acc {m['pixel_acc']}")
                for r in m["per_class"]:
                    print(f"    {r['name']:<16} IoU {r['iou']}  support {r['support']:,}")
                a.out.mkdir(parents=True, exist_ok=True)
                (a.out / "history.json").write_text(json.dumps(
                    {"history": history, "class_weights": {names.get(c, str(c)): float(w[c])
                                                           for c in sorted(cnt)},
                     "report": rep, "args": vars(a) | {"out": str(a.out)}}, indent=2,
                    default=str), encoding="utf-8")
                if m["miou"] is not None and m["miou"] > best:
                    best = m["miou"]
                    best_ep = ep + 1
                    stale = 0
                    model.save_pretrained(str(a.out / "best"))
                    proc.save_pretrained(str(a.out / "best"))
                    (a.out / "best" / "TRAINING_NOTE.txt").write_text(
                        f"Fine-tuned on {len(split['train'])} labelled photos. Garment classes: "
                        f"{', '.join(GARMENTS)}. Base: {BASE_MODEL} (fresh, NOT from an earlier "
                        f"fine-tune).\n"
                        f"Best garment mIoU {best:.4f} on {len(split['val'])} val photos, "
                        f"epoch {best_ep}.\n"
                        + (f"Test split is a CROSS-SUBJECT holdout: {len(split.get('test') or [])}"
                           f" photos from a person never seen in training.\n"
                           if split.get("test") else
                           "No cross-subject holdout in this build - every number here is "
                           "same-person.\n"),
                        encoding="utf-8")
                    print(f"  saved new best (garment mIoU {best:.4f}, epoch {best_ep})")
                else:
                    stale += 1
                    # The previous run kept all 8 epochs and got worse from epoch 4 on: loss fell
                    # 0.9119 -> 0.1170 while val mIoU fell 0.3471 -> 0.2622. Continuing past the
                    # best epoch only costs time and then saves a worse checkpoint.
                    if a.patience and stale >= a.patience:
                        print(f"\nstopping: val garment mIoU has not improved for {stale} epochs "
                              f"(best {best:.4f} at epoch {best_ep})")
                        break

    # Score the BEST checkpoint, not whatever the last epoch left in memory. Early stopping fired at
    # epoch 4 with the best at epoch 1, so reporting the in-memory model reported a worse model than
    # the one actually saved - and on a short run the two differ enough to change the conclusion.
    if not a.eval_only and (a.out / "best" / "config.json").is_file():
        model = SegformerForSemanticSegmentation.from_pretrained(str(a.out / "best")).to("cuda")
        model.eval()
        print(f"\nreloaded the BEST checkpoint ({a.out / 'best'}, best epoch {best_ep})")

    m = evaluate()
    print(f"\nVAL    garment mIoU {m['miou']}  pixel acc {m['pixel_acc']}")
    for r in m["per_class"]:
        print(f"  {r['name']:<16} IoU {r['iou']}  support {r['support']:,}")

    # The number that was missing until now. Every metric printed before this point is measured on
    # photos of people the model trained on, because until three subjects were available that was
    # the only data there was. A split by photo stops regions of one photo leaking across the split;
    # it does not make the model generalise to a new person.
    test = split.get("test") or []
    if test:
        t = evaluate("test")
        print(f"\nTEST   {len(test)} photos held out by SUBJECT - garment mIoU {t['miou']}  "
              f"pixel acc {t['pixel_acc']}")
        for r in t["per_class"]:
            print(f"  {r['name']:<16} IoU {r['iou']}  support {r['support']:,}")
        print("\nThis is the first figure here measured on a person the model never saw. Compare it")
        print("with VAL: a large gap means the model memorised people rather than garments.")
        # --eval-only never trains, so nothing has created a.out yet. Writing the report without
        # this raised FileNotFoundError on exactly the run whose result matters most - the baseline.
        a.out.mkdir(parents=True, exist_ok=True)
        (a.out / "test_report.json").write_text(json.dumps(
            {"val": m, "test": t, "n_test": len(test), "n_val": len(split["val"]),
             "holdout": a.data.name}, indent=2), encoding="utf-8")
    else:
        print("\nno TEST split in split.json - every number above is same-person.")

    print("\nPixel accuracy is not the number to quote. Read the per-class IoU for the four garment")
    print("classes - those are what this project was missing - and check which ones are still None")
    print("for want of examples.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
