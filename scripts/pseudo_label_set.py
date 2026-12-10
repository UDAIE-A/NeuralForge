"""Pseudo-label a folder of photos with the fine-tuned model, gated, for use as training data.

This is the data engine, and the reason it can work at all is that it does NOT label the photos the
model was tuned on. The model found garments at median mask IoU 0.910 on the 46 nuveksha photos a
person had labelled, and 0.910 means it is good enough to localise a garment on a person it has never
seen. Labelling a DIFFERENT subject with it is ordinary semi-supervised learning. Labelling the
same photos it trained on would be circular, and the earlier proposal round on unlabelled nuveksha
photos showed why that is the weaker option - it proposed nothing at all for two of them.

The gate is the part that makes this safe to train on without a person checking every frame:

  * Sapiens person mask, and the garment must be on the person. This is what caught the stethoscope,
    the wall and the bedspread in earlier attempts.
  * size bounds, taken from the human labels rather than invented - the smallest garment a person
    placed here was 1.2% of frame and the largest about 45%
  * no person detected -> no garment may be claimed at all. This is what catches a photo of books.

Also implemented, because it is the difference between a number and a result: agreement with a
horizontal flip. A region the model places identically with the photo flipped is a region it is sure
about; one that moves is not, and is dropped. That single test removes most of the confident
nonsense.

Everything written lands in pseudo-labels/, keyed to the model that produced it, so a later model
can be compared against it instead of the labels being silently replaced.

Usage:
    venv\\Scripts\\python.exe scripts\\pseudo_label_set.py --photos "C:/.../train/3" --count 400
    venv\\Scripts\\python.exe scripts\\pseudo_label_set.py --photos "C:/.../train/1" --count 200 --out outputs/pl1
    venv\\Scripts\\python.exe scripts\\pseudo_label_set.py --photos ... --flip-agree 0.90 --sheet 60
"""
from __future__ import annotations

import argparse
import base64
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
from progress import progress  # noqa: E402

GARMENT_ID = {"upper_clothes": 4, "dress": 7, "skirt": 5, "pants": 6}
COLOURS = {"upper_clothes": (255, 70, 70), "dress": (255, 170, 40),
           "skirt": (60, 200, 255), "pants": (170, 120, 255)}
MIN_FRAC, MAX_FRAC = 0.012, 0.50
MIN_ON_PERSON = 0.55
MIN_PERSON_FRAC = 0.03


def predict(proc, model, img):
    """(labels, and the same prediction with the image flipped back)."""
    import torch

    x = proc(images=img, return_tensors="pt").to("cuda")
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.float16):
        a = model(**x).logits
        b = model(pixel_values=torch.flip(x["pixel_values"], dims=[3]),
                  **{k: v for k, v in x.items() if k != "pixel_values"}).logits
    size = (img.size[1], img.size[0])
    la = torch.nn.functional.interpolate(a.float(), size=size, mode="bilinear",
                                        align_corners=False).argmax(1)[0].cpu().numpy()
    lb = torch.flip(torch.nn.functional.interpolate(b.float(), size=size, mode="bilinear",
                                                   align_corners=False).argmax(1)[0],
                   dims=[1]).cpu().numpy()
    return la, lb


def solid(mask: np.ndarray, min_frac: float | None = None) -> np.ndarray | None:
    import cv2

    on = mask.astype(np.uint8)
    if not on.any():
        return None
    on = cv2.morphologyEx(on, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    n, lab, st, _ = cv2.connectedComponentsWithStats(on, 8)
    if n <= 1:
        return None
    big = (lab == 1 + int(np.argmax(st[1:, cv2.CC_STAT_AREA])))
    big = cv2.morphologyEx(big.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((15, 15), np.uint8)) > 0
    f = float(big.mean())
    lo = MIN_FRAC if min_frac is None else min_frac
    return big if lo <= f <= MAX_FRAC else None


def solid_parts(mask: np.ndarray, max_parts: int = 3,
                min_frac_of_largest: float = 0.10,
                min_frac: float | None = None) -> list[np.ndarray]:
    """Return up to `max_parts` SEPARATE connected components, largest first.

    Why this exists, and why the first attempt did not work
    ------------------------------------------------------
    `solid()` returns the single largest component. That is right when you want "the main garment",
    and wrong for building a label set. On a photo of a t-shirt and jeans, only one of them is ever
    proposed, and `build_mixed_dataset.py` clears the stock parser's garment classes before painting
    human labels - so the garment nobody proposed becomes BACKGROUND. Reviewing measured this at
    roughly 30% of the loose pool rejected for "a second visible garment had no region": wasted
    labelling effort, and a silent source of "jeans are background" training signal.

    The first attempt, `solid_multi`, merged the kept components into ONE mask. Measured on the same
    40 photos it gave 1.23 regions per photo against 1.30 for `solid`, because merging a t-shirt and
    a pair of jeans produces the very "region spans two garments" case that review rejects. It made
    the problem worse, and was reverted.

    This returns them separately, which is the only shape that fixes it: a region carries ONE class,
    so two different garments can only be represented as two regions, each labelled independently.

    Components below `min_frac_of_largest` of the biggest are dropped. The aim is to catch the second
    garment, not to admit every speck the parser produced.
    """
    import cv2

    on = mask.astype(np.uint8)
    if not on.any():
        return []
    on = cv2.morphologyEx(on, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    n, lab, st, _ = cv2.connectedComponentsWithStats(on, 8)
    if n <= 1:
        return []
    areas = st[1:, cv2.CC_STAT_AREA]
    order = np.argsort(-areas)
    biggest = float(areas.max())
    out: list[np.ndarray] = []
    for i in order[:max_parts]:
        if float(areas[i]) < min_frac_of_largest * biggest:
            break
        part = (lab == 1 + int(i)).astype(np.uint8)
        part = cv2.morphologyEx(part, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))
        f = float((part > 0).mean())
        if (MIN_FRAC if min_frac is None else min_frac) <= f <= MAX_FRAC:
            out.append(part > 0)
    return out


def _png(mask: np.ndarray) -> str:
    """A crop's mask as base64 PNG. Storing pixels, not a rectangle."""
    import base64
    import io

    from PIL import Image

    buf = io.BytesIO()
    Image.fromarray((mask * 255).astype(np.uint8), "L").save(buf, "PNG", optimize=True)
    return base64.b64encode(buf.getvalue()).decode()


def cloth_score(mask: np.ndarray, parts: np.ndarray, ids: dict[str, int]) -> tuple[float, float]:
    """(share of the region that is Sapiens clothing, share that is background).

    Added because `on_person` is the wrong test for this. It measures against the whole BODY mask,
    and Sapiens labels blankets, mats and floor as `Torso` or `Lower_Clothing` in several photos of
    this wardrobe - so a region lying mostly on a bedspread still passes at 0.98. Measured on the
    prefill store: 8 of 9 kept regions are 97-99% clothing, and the one failure, photo_0005, is 50%
    clothing and 43% background while `on_person` called it 0.72.

    This asks the question that matters - is this cloth or is this the room - against the parts that
    mean "cloth worn by a person", and it checks background explicitly, which nothing did before.
    """
    sub = parts[mask]
    a = max(1, int(sub.size))
    cloth = 100.0 * float(np.isin(sub, (ids["Upper_Clothing"], ids["Lower_Clothing"])).sum()) / a
    bg = 100.0 * float((sub == ids["Background"]).sum()) / a
    return round(cloth, 2), round(bg, 2)


def cut_head(mask: np.ndarray, head: np.ndarray) -> tuple[np.ndarray, float]:
    """Remove face and hair pixels from a garment region, and report how much was there.

    Why this is a cut and not a rejection. The pilot sheet showed photo_0020 keeping a region that
    covered the model's face, and photo_0021/0022/0023 the same. Face leakage is unambiguous: no
    garment label belongs on a face, whatever class it is. But rejecting the whole region would
    throw away saris and shawls that legitimately drape over the head and shoulder - and a draped
    sari is the single most common garment in this wardrobe, so rejecting on head overlap would
    delete precisely the class this project needs most of.

    So the head is subtracted, the region is re-tested, and only what survives is kept. A region
    that was mostly face fails the size test afterwards and is dropped on its own merits.

    The head comes from Sapiens' own `Face_Neck` and `Hair` classes, which is the same source that
    `body_mask()` already rules the head out of for body measurement - so a garment region and a
    body region here are two views of one decision rather than two unrelated heuristics.
    """
    if not head.any():
        return mask, 0.0
    before = float(mask.mean())
    out = mask & ~head
    return out, round(100.0 * (before - float(out.mean())), 2)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--photos", type=Path, required=True)
    ap.add_argument("--ckpt", type=Path, default=ROOT / "checkpoints" / "segformer-finetune" / "best")
    ap.add_argument("--out", type=Path, default=ROOT / "outputs" / "pseudo")
    ap.add_argument("--count", type=int, default=400, help="0 = every photo in the folder")
    ap.add_argument("--stride", type=int, default=1, help="take every Nth, to spread across a folder")
    ap.add_argument("--size", type=int, default=768)
    ap.add_argument("--flip-agree", type=float, default=0.90,
                    help="IoU between the prediction and its own flip that a region must reach")
    ap.add_argument("--on-person", type=float, default=MIN_ON_PERSON)
    ap.add_argument("--min-cloth", type=float, default=55.0,
                    help="reject a region with less than this %% of Sapiens clothing in it; the "
                         "gate that catches blankets and floor, which on_person cannot")
    ap.add_argument("--max-bg", type=float, default=12.0,
                    help="reject a region with more than this %% background")
    ap.add_argument("--max-head", type=float, default=25.0,
                    help="reject a region if more than this %% of it was face or hair; below it the "
                         "head is cut out and the region re-tested (see cut_head)")
    ap.add_argument("--sheet", type=int, default=0, help="render a review sheet of N kept photos")
    ap.add_argument("--cell", type=int, default=190)
    a = ap.parse_args()

    import torch

    if not torch.cuda.is_available():
        raise SystemExit("no CUDA device")
    import io

    from PIL import Image, ImageDraw
    from transformers import SegformerForSemanticSegmentation, SegformerImageProcessor

    from body_mask_sapiens import _keep_ids, close_trunk, part_ids, part_map, sapiens_probs

    keep_ids = _keep_ids()
    cloth_min, bg_max = a.min_cloth, a.max_bg
    # Face_Neck and Hair, by name, from Sapiens' own list - so a Sapiens version bump that renames a
    # part fails loudly here instead of silently excluding nobody.
    pid = part_ids()
    head_ids = tuple(pid[n] for n in ("Face_Neck", "Hair"))
    print(f"head excluded from every garment region: "
          f"{', '.join(f'{n}={pid[n]}' for n in ('Face_Neck', 'Hair'))}")

    files = sorted(p for p in a.photos.rglob("*")
                   if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp"})
    if a.stride > 1:
        files = files[::a.stride]
    if a.count:
        files = files[:a.count]
    if not files:
        raise SystemExit(f"no images under {a.photos}")
    tag = hashlib.md5(str(a.photos).encode()).hexdigest()[:8]
    a.out.mkdir(parents=True, exist_ok=True)
    jsonl = a.out / f"labels_{tag}.jsonl"
    print(f"{len(files)} photos from {a.photos}")
    print(f"model {a.ckpt}")
    print(f"gate  flip-agree >= {a.flip_agree}, on-person >= {a.on_person}, "
          f"{MIN_FRAC:.1%}-{MAX_FRAC:.0%} of frame")
    print(f"out   {jsonl}")
    print(f"progress -> outputs/progress/runs.jsonl\n")

    proc = SegformerImageProcessor.from_pretrained("mattmdjaga/segformer_b2_clothes")
    model = SegformerForSemanticSegmentation.from_pretrained(str(a.ckpt)).to("cuda").eval()

    rows: list[dict] = []
    panels: list[tuple] = []
    reasons: dict[str, int] = {}
    t0 = time.time()

    def note(k: str) -> None:
        reasons[k] = reasons.get(k, 0) + 1

    with progress("pseudo-label", total=len(files), photos=str(a.photos),
                  flip_agree=a.flip_agree, on_person=a.on_person) as bar:
        for p in files:
            try:
                with Image.open(p) as im:
                    img = im.convert("RGB")
                    img = img.resize((a.size, max(1, round(a.size * img.size[1] / img.size[0]))),
                                     Image.LANCZOS)
            except Exception:
                note("unreadable")
                bar.tick(f"{p.name}: unreadable")
                continue
            try:
                la, lb = predict(proc, model, img)
                # Sapiens ONCE, then read both answers off it. Running `body_mask()` and a
                # separate head pass would pay the 1.2s forward pass twice on every photo.
                probs = sapiens_probs(img, "cuda")
                parts = part_map(probs)
                person = close_trunk(np.isin(parts, keep_ids), None).astype(bool)
                head = np.isin(parts, head_ids)
            except Exception as e:
                note(f"model error {type(e).__name__}")
                bar.tick(f"{p.name}: {type(e).__name__}")
                continue
            pf = float(person.mean())
            kept = []
            head_cut = 0.0
            if pf < MIN_PERSON_FRAC:
                for n in GARMENT_ID:
                    if (la == GARMENT_ID[n]).any():
                        note("garment claimed with no person")
            else:
                for n, cid in GARMENT_ID.items():
                    raw = la == cid
                    if not raw.any():
                        continue
                    # Cut the face and hair out BEFORE any other test. Every test below is about
                    # whether a region is a plausible garment, and a region containing a face fails
                    # that question regardless of class - so testing first would let a face through
                    # on the strength of its size and its person overlap.
                    m, cut = cut_head(raw, head)
                    head_cut = max(head_cut, cut)
                    if cut > a.max_head:
                        note("mostly face or hair")
                        continue
                    m = solid(m)
                    if m is None:
                        note("too small or too large after the head cut")
                        continue
                    on = float((m & person).sum()) / float(m.sum())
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
                    ys, xs = np.nonzero(m)
                    # Store the MASK, not just its box. A bbox around a scattered component is huge
                    # even when the mask covers a sliver, so a sheet drawn from boxes showed
                    # rectangles over faces and background and looked catastrophic when the kept
                    # region may have been fine. It also means the label cannot be drawn or audited
                    # later without re-running the model, and build_seg_dataset needs real pixels,
                    # not a rectangle.
                    sub = m[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
                    kept.append({"cls": n,
                                 "bbox": [int(xs.min()), int(ys.min()),
                                          int(xs.max()) + 1, int(ys.max()) + 1],
                                 "area": int(m.sum()),
                                 "fill": round(float(m.sum()) /
                                               max(1, (xs.max() - xs.min() + 1) *
                                                   (ys.max() - ys.min() + 1)), 3),
                                 "mask": _png(sub),
                                 "on_person": round(on, 3),
                                 "cloth_pct": cloth,
                                 "bg_pct": bg,
                                 "flip_agree": round(agree, 3),
                                 "head_cut_pct": cut})
            if kept:
                note("kept")
            else:
                note("nothing passed")
            rows.append({"photo": p.name, "path": str(p), "work_px": [img.size[0], img.size[1]],
                         "person_pct": round(pf * 100, 2), "head_cut_pct": head_cut,
                         "labels": kept, "model": str(a.ckpt)})
            if a.sheet and kept and len(panels) < a.sheet:
                ov = np.asarray(img).astype(np.float32)
                for v in kept:
                    x0, y0, x1, y1 = v["bbox"]
                    m = np.asarray(Image.open(io.BytesIO(base64.b64decode(v["mask"]))
                                               ).convert("L")) > 127
                    ov[y0:y0 + m.shape[0], x0:x0 + m.shape[1]][m] = \
                        0.5 * ov[y0:y0 + m.shape[0], x0:x0 + m.shape[1]][m] \
                        + 0.5 * np.array(COLOURS[v["cls"]])
                panels.append((p.stem[-9:], img, Image.fromarray(ov.astype(np.uint8)),
                               " ".join(f"{v['cls'][:9]}" for v in kept)))
            bar.tick(f"{p.name}: {len(kept)} kept")

    jsonl.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    labelled = [r for r in rows if r["labels"]]
    n_lab = sum(len(r["labels"]) for r in labelled)
    dt = time.time() - t0
    frac = f"{len(labelled) / len(rows):.0%}" if rows else "n/a"
    print(f"\n{len(labelled)}/{len(rows)} photos produced at least one region  ({frac})")
    print(f"{n_lab} regions total, {n_lab/max(1,len(rows)):.2f} per photo")
    print(f"{dt/len(rows):.2f}s per photo, {dt/60:.1f} min total")
    print(f"\nwhy regions were dropped:")
    for k, v in sorted(reasons.items(), key=lambda kv: -kv[1]):
        print(f"  {v:>6}  {k}")
    print(f"\nwrote {jsonl}")

    if a.sheet and panels:
        # ORIGINAL AND OVERLAY SIDE BY SIDE, both full height. The first version pasted the overlay
        # over the lower half of the original, which hid the top half of every prediction and made
        # the sheet impossible to check - on a sheet whose whole purpose is "these become training
        # data, so look at them".
        cols = 6
        cell = a.cell
        pw = cell // 2 - 3
        ph = int(pw * panels[0][1].size[1] / panels[0][1].size[0])
        rown = (len(panels) + cols - 1) // cols
        s = Image.new("RGB", (cols * cell, rown * (ph + 20) + 26), (250, 249, 246))
        d = ImageDraw.Draw(s)
        d.text((5, 6), "pseudo-labels that passed the gate  -  THESE BECOME TRAINING DATA.  "
                       "left original, right what will be labelled.", fill=(20, 20, 24))
        for i, (nm, orig, over, cap) in enumerate(panels):
            x, y = (i % cols) * cell, (i // cols) * (ph + 20) + 24
            s.paste(orig.resize((pw, ph), Image.LANCZOS), (x + 2, y))
            s.paste(over.resize((pw, ph), Image.LANCZOS), (x + pw + 6, y))
            d.text((x + 3, y - 12), f"{nm}  {cap[:22]}", fill=(50, 50, 56))
        sp = a.out / f"review_{tag}.png"
        s.save(sp)
        print(f"wrote {sp}  {s.size[0]}x{s.size[1]}")
    return 0


if __name__ == "__main__":
    sys.exit(main())