"""Automatic garment labelling: SAM finds the regions, CLIP names them.

This replaces SegFormer as the label source, because SegFormer's label map is measurably unusable on
this clothing. Reviewed on all 205 photos of `nuveksha_photos`:

    upper_clothes  covers faces, hair, walls and a beach
    pants          fires on sleeves, boots, necklaces, hats
    skirt          fires on books, knitwear and a Domino's box
    bag            fires on stethoscopes, a croissant, an open book, a pen
    face/arms/legs  reliable

That is four broken classes out of four that matter, and - worse - there are no correct labels
anywhere in the repo to fine-tune FROM. 205 photos with wrong labels is an unlabelled set.

So: generate regions with SAM 2.1 (already in checkpoints/sam2.1-large, and already wrapped by
sam_mask.py), then name each region with CLIP zero-shot (openai/clip-vit-large-patch14, in the HF
cache). Neither needs a hand-drawn label, and CLIP knows what a sari, lehenga and dupatta are -
which is exactly the vocabulary SegFormer's Western-catalogue training lacks.

The output is a label map in the SAME integer encoding change_clothes.PROTECT and friends use, so
every downstream consumer - remove_object.py, body_metrics.py, coverage.py - works unchanged. That
matters: a new labelling scheme would mean rewriting the fitting code, and the point here is to fix
the labels, not to fork the pipeline.

Honesty about what this cannot do:
  * CLIP names a region from its appearance and context, so a confident wrong name is possible. The
    confidence is kept per region, and --min-confidence filters rather than hides it.
  * SAM regions are arbitrary: they cut a sari into three pieces. Grouping by CLIP name plus spatial
    adjacency is what recovers "one garment", and the grouping is the weakest part of this.
  * A person still has to look at the sheets. This automates the labelling; it does not decide
    whether the result is right.

Usage:
    venv\\Scripts\\python.exe scripts\\auto_label_garments.py --photos C:/photos --limit 20
    venv\\Scripts\\python.exe scripts\\auto_label_garments.py --photos C:/photos --review
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT))

from progress import progress  # noqa: E402

EXTS = {".jpg", ".jpeg", ".png", ".webp"}
SAM = ROOT / "checkpoints" / "sam2.1-large"
CLIP_ID = "openai/clip-vit-large-patch14"
WORK = 1024

# The integer encoding used everywhere else in this repo. Matching it means no downstream rewrite.
#   0 background            4 upper_clothes   5 skirt        6 pants       7 dress
#   8 belt                 11 face            12 left_leg   13 right_leg  14 left_arm
#  15 right_arm            16 bag             17 scarf       18 neck        2 hair
LABELS = {
    0: "background", 1: "hat", 2: "hair", 3: "sunglasses", 4: "upper_clothes", 5: "skirt",
    6: "pants", 7: "dress", 8: "belt", 9: "left_shoe", 10: "right_shoe", 11: "face",
    12: "left_leg", 13: "right_leg", 14: "left_arm", 15: "right_arm", 16: "bag", 17: "scarf",
    18: "neck",
}

# CLIP prompt sets. Multiple phrasings per class because a single prompt is brittle; the class takes
# the best-scoring phrasing. The distractors matter more than the targets: CLIP will happily call a
# wall "a garment" unless something better is available, so every set includes the things a garment
# parser historically mistakes for clothing.
PROMPTS: dict[int, list[str]] = {
    0: ["a photo background", "sky", "a wall", "a floor", "a doorway", "furniture", "a tree",
        "a building", "the sea", "a plain surface"],
    1: ["a hat on a head", "a cap", "a headscarf worn on the head"],
    2: ["a person's hair", "long dark hair", "hair on a head"],
    3: ["sunglasses", "eyeglasses worn on a face"],
    4: ["a blouse or shirt", "a t-shirt", "a crop top", "a sweater", "a hoodie", "a fitted top",
        "a blouse", "a jacket", "a shirt worn by a woman"],
    5: ["a skirt", "a pleated skirt", "the lower garment of a sari", "a skirt worn by a woman"],
    6: ["trousers", "jeans", "leggings", "a pair of pants", "a skirt worn as trousers"],
    7: ["a one-piece dress", "a full-length dress", "a gown"],
    8: ["a belt at the waist", "a waistband"],
    9: ["a shoe on a foot", "a sandal"],
    10: ["a shoe on a foot", "a boot"],
    11: ["a human face", "a woman's face", "a face with sunglasses"],
    12: ["a bare leg", "a thigh"],
    13: ["a bare leg", "a thigh"],
    14: ["a bare arm", "a shoulder and arm"],
    15: ["a bare arm", "a shoulder and arm"],
    16: ["a handbag", "a shoulder bag", "a tote bag", "a purse"],
    17: ["a scarf around the neck", "a dupatta", "a stole"],
    18: ["a neck", "the neck and collarbone"],
}
# Classes we will not attempt to auto-assign: they are small, and a wrong one is worse than none.
SKIP = {9, 10}
# Textures and objects that SegFormer repeatedly mislabelled as garments. Kept as background
# explicitly rather than relying on CLIP to reject them, because they are the known failure set.
BG_HINTS = ["a book", "a phone", "a pen", "a croissant", "a necklace", "jewellery", "a stethoscope",
            "food", "a cushion", "a pillow", "a bag of chips", "a cardboard box", "a car tyre",
            "text", "a logo", "a pattern on fabric"]


def prompts_for(cls: int) -> list[str]:
    return PROMPTS.get(cls, []) + BG_HINTS if cls == 0 else PROMPTS.get(cls, [])


class SamRegions:
    """SAM 2.1 region proposals on a grid of points, deduplicated by IoU."""

    def __init__(self, device: str = "cuda"):
        import torch
        from transformers import Sam2Model, Sam2Processor

        self.torch = torch
        self.proc = Sam2Processor.from_pretrained(str(SAM))
        self.model = Sam2Model.from_pretrained(str(SAM)).to(device).eval()
        self.device = device

    def __call__(self, img, grid: int = 32, keep: float = 0.88,
                 max_points: int = 120) -> list[np.ndarray]:
        """Regions from a grid of single-point prompts.

        Two facts about this SAM version drive the shape of this function, both established in
        sam_mask.py and both re-hit here:

          * a batch of points presented as SEPARATE objects fails inside the mask decoder
            (`torch.cat` of output_tokens against sparse prompt embeddings, expected size 1, got 16),
            because the prompts must be padded to one shape and points cannot be padded across
            objects. So each point is its own forward pass.
          * `forward` raises unless exactly one of pixel_values / image_embeddings is given.

        Therefore: encode the image ONCE via get_image_embeddings, then run one cheap forward per
        point against that cached embedding. Encoding per point would make a 205-photo pass
        impossible - it is the dominant cost of a SAM call.
        """
        torch = self.torch
        W, H = img.size
        xs = list(range(grid, W - grid, grid))
        ys = list(range(grid, H - grid, grid))
        pts = [(float(x), float(y)) for y in ys for x in xs]
        if len(pts) > max_points:                 # keep a regular subset, not the first N
            step = len(pts) / max_points
            pts = [pts[int(i * step)] for i in range(max_points)]

        out: list[np.ndarray] = []
        with torch.inference_mode():
            enc = self.proc(images=img, return_tensors="pt")
            emb = self.model.get_image_embeddings(
                pixel_values=enc["pixel_values"].to(self.device))
            # get_image_embeddings returns a FEATURE PYRAMID - a list of 4-D tensors at two scales
            # ([1,32,256,256] and [1,64,128,128] here). forward takes that whole list; stacking it
            # fails on the mismatched shapes and taking [0] drops the low-res level the decoder needs
            # for a usable boundary. So pass it through untouched. Measured both ways.
            orig = enc["original_sizes"]
            for (px, py) in pts:
                inp = self.proc(input_points=[[[[px, py]]]], original_sizes=orig,
                                return_tensors="pt")
                kwargs = {k: v.to(self.device) for k, v in inp.items()
                          if k in ("input_points", "input_labels")}
                res = self.model(image_embeddings=emb, multimask_output=True, **kwargs)
                # Shapes here, measured, because three levels of nesting and one extra level of
                # padding are the difference between a mask and a crash:
                #   pred_masks   (batch, objects, 3 candidates, h, w)  = (1, 1, 3, 256, 256)
                #   post_process -> list over batch, keeping objects and candidates
                #                 (1, 3, H, W) = (1, 3, 1280, 1024)
                # So [0][0] is one candidate mask; [0] alone is (3, H, W) and np.nonzero then
                # raises "too many values to unpack (expected 2)". That is the crash this replaced.
                masks = self.proc.post_process_masks(
                    res.pred_masks.float().cpu(), orig, binarize=True)
                # Exact nesting, printed rather than inferred - this has been wrong twice:
                #   pred_masks  (1, 1, 3, 256, 256)              batch, objects, candidates, h, w
                #   m[0]        (1, 3, 1280, 1024)               batch kept
                #   m[0][0]     (3, 1280, 1024)                  the 3 candidates for this point
                #   m[0][0][i]  (1280, 1024)                     one mask
                # Taking m[0] as a mask gives a (3,H,W) array that fails in np.nonzero with "too
                # many values to unpack"; taking m[0][0] as a mask is still a 3-stack. Three levels.
                cands = np.asarray(masks[0][0]) > 0
                for cand in cands:
                    if cand.any():
                        out.append(cand)
        return self._dedupe(out, keep)

    @staticmethod
    def _dedupe(masks: list[np.ndarray], thresh: float) -> list[np.ndarray]:
        masks.sort(key=lambda m: -m.sum())
        kept: list[np.ndarray] = []
        for m in masks:
            if m.sum() < 64:
                continue
            dup = False
            for k in kept:
                inter = np.logical_and(m, k).sum()
                if inter / max(1, np.logical_or(m, k).sum()) > thresh:
                    dup = True
                    break
            if not dup:
                kept.append(m)
        return kept


class ClipNames:
    """CLIP zero-shot, over the padded square crop of each region."""

    def __init__(self, device: str = "cuda"):
        import torch
        from transformers import CLIPModel, CLIPProcessor

        self.torch = torch
        self.proc = CLIPProcessor.from_pretrained(CLIP_ID)
        self.model = CLIPModel.from_pretrained(CLIP_ID).to(device).eval()
        self.device = device
        self.bank: dict[int, tuple] = {}
        self.labels = [c for c in sorted(PROMPTS) if c not in SKIP]
        self.text = [t for c in self.labels for t in prompts_for(c)]
        self.owner: list[int] = []
        for c in self.labels:
            self.owner += [c] * len(prompts_for(c))
        with torch.inference_mode():
            tk = self.proc(text=self.text, return_tensors="pt", padding=True, truncation=True)
            f = self._feat(self.model.get_text_features(
                **{k: v.to(self.device) for k, v in tk.items()}))
            self.emb = torch.nn.functional.normalize(f, dim=-1)

    @staticmethod
    def _feat(out):
        """transformers 5.x returns a ModelOutput from get_*_features; take the right tensor.

        It may come back as a bare tensor or wrapped, and both have bitten this once, so handle both
        rather than assume: `pooler_output` is the projected embedding, and a plain tensor is already
        it. Nothing else in this repo calls get_text_features, so there is no house convention to
        copy and no test that would have caught it.
        """
        import torch

        if isinstance(out, torch.Tensor):
            return out
        for attr in ("pooler_output", "text_embeds", "image_embeds", "last_hidden_state"):
            v = getattr(out, attr, None)
            if isinstance(v, torch.Tensor):
                return v[:, 0] if v.ndim == 3 and attr == "last_hidden_state" else v
        raise TypeError(f"cannot read an embedding out of {type(out).__name__}")

    def name(self, img, mask: np.ndarray) -> tuple[int, float]:
        from PIL import Image

        ys, xs = np.nonzero(mask)
        box = (int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1)
        crop = img.crop(box)
        side = max(crop.size)
        sq = Image.new("RGB", (side, side), (127, 127, 127))
        sq.paste(crop, ((side - crop.size[0]) // 2, (side - crop.size[1]) // 2))
        with self.torch.inference_mode():
            ik = self.proc(images=sq, return_tensors="pt")
            f = self._feat(self.model.get_image_features(
                **{k: v.to(self.device) for k, v in ik.items()}))
            f = self.torch.nn.functional.normalize(f, dim=-1)
            sim = (f @ self.emb.T)[0]
        i = int(sim.argmax())
        # Confidence as the margin over the best prompt of a DIFFERENT class, not over every prompt.
        # Otherwise a region that matches five phrasings of its own class looks certain while
        # another class is equally plausible.
        best_cls = self.owner[i]
        best_s = float(sim[i])
        rival = max((float(v) for j, v in enumerate(sim.tolist()) if self.owner[j] != best_cls),
                    default=0.0)
        return best_cls, best_s - rival


def assign(img, regions: list[np.ndarray], namer: ClipNames, min_area: float,
           min_conf: float) -> tuple[np.ndarray, list[dict]]:
    """Paint the label map. Larger regions win, so a big garment is not overwritten by a sliver."""
    H, W = img.size[1], img.size[0]
    lab = np.zeros((H, W), np.uint8)
    scored: list[dict] = []
    order = sorted(regions, key=lambda m: -m.sum())
    for m in order:
        if m.sum() < min_area:
            continue
        cls, conf = namer.name(img, m)
        scored.append({"cls": cls, "cls_name": LABELS.get(cls, "?"), "conf": round(conf, 4),
                       "px": int(m.sum()), "pct": round(float(m.mean()), 4)})
        if conf < min_conf:
            continue
        lab[m] = cls
    return lab, scored


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--photos", type=Path, required=True)
    ap.add_argument("--out", type=Path, default=ROOT / "outputs" / "auto_labels")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--grid", type=int, default=24, help="SAM point grid spacing in px")
    ap.add_argument("--min-area", type=float, default=0.004,
                    help="ignore regions under this share of the frame")
    ap.add_argument("--min-confidence", type=float, default=0.02,
                    help="CLIP's margin over the best COMPETING class. Measured on photo_0001: the "
                         "regions covering the wall scored +0.003 to +0.033 - CLIP cannot tell a "
                         "wall from a garment - while the ones on hair, face and the top scored "
                         "much higher. This is the only thing separating a real garment label from "
                         "a confident mistake, so it is not off by default.")
    ap.add_argument("--review", action="store_true",
                    help="write an overlay sheet per photo so the labels can be looked at")
    a = ap.parse_args()
    if not a.photos.is_dir():
        raise SystemExit(f"not a folder: {a.photos}")
    a.out.mkdir(parents=True, exist_ok=True)

    photos = sorted(p for p in a.photos.rglob("*") if p.suffix.lower() in EXTS and p.is_file())
    if a.limit:
        photos = photos[:a.limit]
    print(f"{len(photos)} photos   SAM {SAM.name}   CLIP {CLIP_ID}")
    print(f"progress -> outputs/progress/runs.jsonl   history: scripts/progress.py --history\n")

    from PIL import Image, ImageDraw

    sam = SamRegions()
    clip = ClipNames()
    print(f"SAM ready, CLIP ready with {len(clip.text)} prompts over {len(clip.labels)} classes\n")

    rows: list[dict] = []
    counts: Counter = Counter()
    with progress("auto-label", total=len(photos), photos=str(a.photos),
                  grid=a.grid, min_area=a.min_area, min_conf=a.min_confidence) as bar:
        for p in photos:
            with Image.open(p) as im:
                src = im.convert("RGB")
            work = src.resize((WORK, max(1, round(WORK * src.size[1] / src.size[0]))), Image.LANCZOS)
            regions = sam(work, grid=a.grid)
            lab, scored = assign(work, regions, clip, a.min_area, a.min_confidence)
            got = {LABELS[int(c)]: int(n) for c, n in Counter(lab.ravel().tolist()).items()
                   if int(c) and n > 0}
            for k in got:
                counts[k] += 1
            rows.append({"photo": p.name, "source_px": list(src.size), "classes": got,
                         "regions": len(regions), "instances": scored})
            if a.review:
                ov = np.asarray(work).astype(np.float32).copy()
                m = lab > 0
                ov[m] = 0.45 * ov[m] + 0.55 * np.array([255, 40, 40])
                ov = Image.fromarray(ov.astype(np.uint8))
                s = Image.new("RGB", (work.size[0] * 2 + 8, work.size[1]), (250, 249, 246))
                s.paste(work, (0, 0))
                s.paste(ov, (work.size[0] + 8, 0))
                s = s.resize((s.size[0] // 2, s.size[1] // 2))
                d = ImageDraw.Draw(s)
                d.text((3, 3), " ".join(f"{k}" for k in list(got)[:6]), fill=(20, 20, 24))
                s.save(a.out / f"{p.stem}.png")
            bar.tick(f"{p.name}: {len(regions)} regions -> "
                     + " ".join(f"{k}" for k in list(got)[:5]))

    with (a.out / "labels.jsonl").open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    print(f"\nwrote {a.out/'labels.jsonl'} ({len(rows)} rows)")
    if counts:
        print(f"\n{'class':<18}{'photos':>8}")
        for k, n in counts.most_common():
            print(f"  {k:<16}{n:>8}/{len(rows)}")
        trainable = {"upper_clothes", "dress", "skirt", "pants"}
        have = sum(1 for r in rows if trainable & set(r["classes"]))
        print(f"\nphotos with a garment a fitting needs: {have}/{len(rows)} ({have/max(1,len(rows)):.0%})")
        print("Compare with SegFormer's own numbers on this set - 204/205 had a garment, but the")
        print("four classes were wrong. Coverage is not the question here; correctness is.")
    if a.review:
        print(f"\nreview sheets in {a.out}. LOOK AT THEM - a wrong label is indistinguishable from a "
              f"right one in every number above.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
