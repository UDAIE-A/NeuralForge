"""Run the model on chosen photos and show what it actually does, next to the human labels.

A number hides more than it shows here. `garment mIoU 0.24` tells you nothing about whether the
mask sits on the garment, whether the name is right, or whether it painted a face - and all three
are separate failures with separate fixes. So this renders three panels per photo:

    original  |  what the model predicted  |  what a person labelled (if that photo has labels)

The third panel is the point. Without it a good-looking overlay is unfalsifiable - which is exactly
how the first contact sheet in this project showed rectangles over faces and looked catastrophic,
and how a later one looked fine while hiding two swapped answers.

Photos are given by name so the same set can be re-run after any change and compared like for like.

Usage:
    venv\\Scripts\\python.exe scripts\\demo_model.py --photos photo_0001.jpg photo_0013.jpg
    venv\\Scripts\\python.exe scripts\\demo_model.py --pick 6 --ckpt checkpoints/segformer-v2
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

GARMENT_ID = {"upper_clothes": 4, "dress": 7, "skirt": 5, "pants": 6}
COLOURS = {"upper_clothes": (255, 70, 70), "dress": (255, 170, 40),
           "skirt": (60, 200, 255), "pants": (170, 120, 255)}
WORK = 768


def tint(img: np.ndarray, lab: np.ndarray, title: str) -> np.ndarray:
    out = img.astype(np.float32).copy()
    for name, cid in GARMENT_ID.items():
        m = lab == cid
        if m.any():
            out[m] = 0.42 * out[m] + 0.58 * np.array(COLOURS[name], dtype=np.float32)
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--photos", nargs="*", default=[])
    ap.add_argument("--pick", type=int, default=6)
    ap.add_argument("--from-dir", type=Path, default=None,
                    help="folder to pick from; defaults to the original 205-photo set")
    ap.add_argument("--ckpt", type=Path, default=ROOT / "checkpoints" / "segformer-holdout_s2" / "best")
    ap.add_argument("--out", type=Path, default=ROOT / "outputs" / "demo")
    ap.add_argument("--cell", type=int, default=400)
    a = ap.parse_args()

    # A training run writes its model to <out>/best, so pointing --ckpt at <out> is a natural thing
    # to do and it silently fails if the path is checked without falling back.
    if not (a.ckpt / "config.json").is_file() and (a.ckpt / "best" / "config.json").is_file():
        print(f"{a.ckpt} holds a training run; using {a.ckpt / 'best'}")
        a.ckpt = a.ckpt / "best"
    if not (a.ckpt / "config.json").is_file():
        raise SystemExit(f"no model at {a.ckpt}")
    src = a.from_dir or Path(r"C:\Users\udayk\OneDrive\Desktop\insta\nuveksha_photos")

    import torch

    from PIL import Image, ImageDraw
    from transformers import SegformerForSemanticSegmentation, SegformerImageProcessor

    from change_clothes import segment

    from body_mask_sapiens import body_mask

    # Human labels, for the third panel. This set is the ONLY ground truth in the project, and it is
    # why the demo is restricted to photos that have labels wherever possible.
    dj = ROOT / "outputs" / "seg_v3" / "dataset.json"
    human: dict[str, np.ndarray] = {}
    if dj.is_file():
        for r in json.loads(dj.read_text(encoding="utf-8"))["rows"]:
            if Path(r["label_path"]).is_file():
                human[r["photo"]] = np.asarray(Image.open(r["label_path"]))

    if a.photos:
        files = [src / p for p in a.photos]
        missing = [f.name for f in files if not f.is_file()]
        if missing:
            raise SystemExit(f"not in {src}: {missing}")
    else:
        pool = sorted(p for p in src.glob("*.jpg"))
        # Prefer photos with human labels: a demo with nothing to compare against proves nothing.
        withlab = [p for p in pool if p.name in human]
        files = (withlab or pool)[:a.pick]
    print(f"model {a.ckpt}")
    print(f"{len(files)} photos from {src}")
    print(f"{sum(1 for f in files if f.name in human)} of them have human labels\n")

    proc = SegformerImageProcessor.from_pretrained("mattmdjaga/segformer_b2_clothes")
    model = SegformerForSemanticSegmentation.from_pretrained(str(a.ckpt)).to("cuda").eval()

    rows = []
    with progress("demo", total=len(files), ckpt=a.ckpt.name) as bar:
        for p in files:
            with Image.open(p) as im:
                img = im.convert("RGB")
                img = img.resize((WORK, max(1, round(WORK * img.size[1] / img.size[0]))),
                                 Image.LANCZOS)
            x = proc(images=img, return_tensors="pt").to("cuda")
            with torch.inference_mode(), torch.autocast("cuda", dtype=torch.float16):
                logits = model(**x).logits
            pred = torch.nn.functional.interpolate(
                logits.float(), size=(img.size[1], img.size[0]), mode="bilinear",
                align_corners=False).argmax(1)[0].cpu().numpy()

            g = np.isin(pred, list(GARMENT_ID.values()))
            pct = 100.0 * float(g.mean())
            said = {n: round(100.0 * float((pred == c).sum()) / max(1, int(g.sum())), 1)
                    for n, c in GARMENT_ID.items() if (pred == c).any()}
            person = body_mask(img, device="cuda").astype(bool)
            on_person = round(float((g & person).sum()) / max(1, int(g.sum())), 3)

            hl = human.get(p.name)
            agree = None
            h = None
            if hl is not None:
                # Resize to the PREDICTION's shape, not to img.size. The label map is stored at its
                # own work_px and can differ by a few pixels from this render, which raised
                # "boolean index did not match indexed array along axis 0" - a crash on the very
                # panel that exists to check the model.
                h = np.asarray(Image.fromarray(hl).resize((pred.shape[1], pred.shape[0]),
                                                        Image.NEAREST))
                if h.shape != pred.shape:
                    print(f"  {p.name}: label map {hl.shape} vs prediction {pred.shape} - skipped")
                    h = None
            if h is not None:
                hg = np.isin(h, list(GARMENT_ID.values()))
                if hg.any() and g.any():
                    agree = round(float((hg & g).sum()) / float((hg | g).sum()), 3)

            base = np.asarray(img)
            panels = [base, tint(base, pred, "pred")]
            panels.append(tint(base, h, "human") if h is not None else np.zeros_like(base))
            rows.append((p.stem[-9:], panels, f"{pct:.0f}% " + " ".join(said),
                         f"on-person {on_person:.0%}",
                         f"IoU vs human {agree}" if agree is not None else "no human label"))
            bar.tick(f"{p.name}: {pct:.1f}% " + " ".join(said))
        bar.finish()

    a.out.mkdir(parents=True, exist_ok=True)
    pw = a.cell
    # rows[0][1][0] is a numpy array (np.asarray of the PIL image), so it has .shape, not .size[1].
    _h, _w = rows[0][1][0].shape[:2]
    ph = int(pw * _h / _w)
    s = Image.new("RGB", (3 * pw + 16, len(rows) * (ph + 46) + 30), (250, 249, 246))
    d = ImageDraw.Draw(s)
    d.text((5, 6), "left original   |   middle WHAT THE MODEL SAID   |   right what a PERSON labelled"
                   "     red upper_clothes  orange dress  cyan skirt  purple pants", fill=(20, 20, 24))
    for i, (nm, panels, said, onp, ag) in enumerate(rows):
        y = 28 + i * (ph + 46)
        for j, arr in enumerate(panels):
            im = Image.fromarray(arr.astype(np.uint8)).resize((pw - 6, ph - 6), Image.LANCZOS)
            s.paste(im, (j * (pw + 4) + 4, y))
        d.text((6, y + ph - 2), f"{nm}  model: {said}", fill=(30, 30, 36))
        d.text((6, y + ph + 10), f"{onp}   {ag}", fill=(90, 90, 100))
    out = a.out / "demo_model.png"
    s.save(out)
    print(f"\nwrote {out}  {s.size[0]}x{s.size[1]}")
    for nm, _, said, onp, ag in rows:
        print(f"  {nm:<10} {said:<34} {onp:<14} {ag}")
    return 0


if __name__ == "__main__":
    sys.exit(main())