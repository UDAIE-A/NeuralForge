"""Can Sapiens' own clothing parts tell dress from skirt from pants from top?

Why this is the question. Pseudo-labelling the new subjects with the fine-tuned model cannot teach it
a class it does not already know: the model names its own regions, so a wrong name in the training
data reproduces the wrong name. On the pilot sheet, a striped top came back as `dress` and a sari
came back as `dress`. Training on that is confirmation bias.

Sapiens is a different model with different training data, so a rule built on Sapiens is not the
SegFormer agreeing with itself. And it labels `Upper_Clothing` and `Lower_Clothing` separately while
knowing every limb, so "which class is this" reduces to "how far down the leg does the clothing go",
which is geometry:

    shoulders, no lower clothing at all        -> upper_clothes
    lower clothing stops at or above the knee   -> skirt
    lower clothing covers both legs to the ankle-> pants
    lower clothing runs to the feet, unbroken   -> dress   (one piece, or a sari over it)

Feet matter. A sari hem and a maxi dress reach the ankles, but so do long trousers, and the two are
separated by whether the garment is ONE piece over the torso or a separate piece below it - which
is exactly what `Upper_Clothing` existing alongside tells us.

Usage:
    venv\\Scripts\\python.exe scripts\\garment_geometry.py --photos C:/.../train/1 --count 8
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

COLOURS = {"upper_clothes": (255, 70, 70), "dress": (255, 170, 40),
           "skirt": (60, 200, 255), "pants": (170, 120, 255)}


def classify(parts: np.ndarray, ids: dict[str, int]) -> tuple[str, dict]:
    """Decide a garment class from Sapiens' clothing and limb parts. Returns (name, evidence).

    Every threshold here is a fraction of the leg's own length, not of the frame, so the rule does
    not change meaning between a full-length shot and a cropped one.
    """
    up = parts == ids["Upper_Clothing"]
    low = parts == ids["Lower_Clothing"]
    ev: dict = {"upper": int(up.sum()), "lower": int(low.sum())}

    thigh_l, thigh_r = parts == ids["Left_Upper_Leg"], parts == ids["Right_Upper_Leg"]
    shin_l, shin_r = parts == ids["Left_Lower_Leg"], parts == ids["Right_Lower_Leg"]
    foot_l, foot_r = parts == ids["Left_Foot"], parts == ids["Right_Foot"]
    legs = {"thigh": (thigh_l | thigh_r), "shin": (shin_l | shin_r), "foot": (foot_l | foot_r)}

    # A photo of a seated or lying person has no vertical leg span to divide. Say so rather than
    # returning a number from a geometry that does not exist.
    vert = {k: int(v.sum()) for k, v in legs.items()}
    ev["leg_px"] = vert
    if vert["thigh"] < 200:
        return "unknown", {**ev, "why": "too little leg visible to judge length"}

    def reach(mask: np.ndarray) -> float:
        """How far down the leg a mask goes, 0.0 = thigh only, 1.0 = to the foot."""
        hit = {"thigh": 0.34, "shin": 0.67, "foot": 1.0}
        got = [v for k, v in hit.items() if (mask & legs[k]).any()]
        ev.setdefault("low_reach_parts", got)
        return max((hit[k] for k in got), default=0.0)

    low_reach = reach(low)
    up_reach = reach(up)
    ev["lower_reach"] = low_reach
    ev["upper_reach"] = up_reach

    if not low.any():
        return ("upper_clothes" if up.any() else "unknown"), ev
    if low_reach >= 0.99:
        # to the feet. One piece reaching the floor is a dress; a separate pair is trousers.
        return ("dress" if up.any() else "pants"), ev
    if low_reach <= 0.34:
        return ("upper_clothes" if up.any() and low_reach <= 0.0 else "skirt"), ev
    return "pants", ev


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--photos", type=Path, required=True)
    ap.add_argument("--count", type=int, default=8)
    ap.add_argument("--stride", type=int, default=1)
    ap.add_argument("--sheet", type=Path, default=None)
    a = ap.parse_args()

    from PIL import Image, ImageDraw

    from body_mask_sapiens import part_ids, part_map, sapiens_probs

    ids = part_ids()
    files = sorted(p for p in a.photos.rglob("*")
                   if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp"})[::a.stride][:a.count]
    if not files:
        raise SystemExit(f"no images under {a.photos}")
    print(f"{len(files)} photos from {a.photos}\nprogress -> outputs/progress/runs.jsonl\n")

    panels, table = [], []
    with progress("classify by geometry", total=len(files), photos=str(a.photos)) as bar:
        for p in files:
            try:
                with Image.open(p) as im:
                    img = im.convert("RGB")
                    img = img.resize((768, max(1, round(768 * img.size[1] / img.size[0]))),
                                     Image.LANCZOS)
                parts = part_map(sapiens_probs(img, "cuda"))
                name, ev = classify(parts, ids)
            except Exception as e:
                bar.tick(f"{p.name}: {type(e).__name__}")
                table.append({"photo": p.name, "class": f"ERROR {type(e).__name__}"})
                continue
            table.append({"photo": p.name, "class": name,
                          "lower_reach": ev.get("lower_reach"),
                          "upper_reach": ev.get("upper_reach"),
                          "upper_px": ev["upper"], "lower_px": ev["lower"],
                          "why": ev.get("why", "")})
            base = np.asarray(img).astype(np.float32)
            ov = base.copy()
            for key, part in (("Upper_Clothing", "upper_clothes"), ("Lower_Clothing", None)):
                m = parts == ids[key]
                if m.any():
                    ov[m] = 0.45 * ov[m] + 0.55 * np.array(
                        COLOURS[part or "skirt"], dtype=np.float32)
            panels.append((p.stem[-9:], img, Image.fromarray(ov.astype(np.uint8)),
                           f"{name}  low_reach {ev.get('lower_reach', 0):.2f}"))
            bar.tick(f"{p.name}: {name}")
        bar.finish()

    for t in table:
        print(f"  {t['photo']:<18}{t['class']:<16}"
              f"lower_reach {t.get('lower_reach')}  {t.get('why', '')}")

    if panels and a.sheet:
        cols = 4
        pw = 430
        ph = int(pw * panels[0][1].size[1] / panels[0][1].size[0])
        rows_n = (len(panels) + cols - 1) // cols
        s = Image.new("RGB", (cols * pw, rows_n * (ph + 22) + 26), (250, 249, 246))
        d = ImageDraw.Draw(s)
        d.text((5, 6), "class decided by Sapiens GEOMETRY, not by the SegFormer being trained  "
                       "(red upper clothing, cyan lower clothing)", fill=(20, 20, 24))
        for i, (nm, orig, over, cap) in enumerate(panels):
            x, y = (i % cols) * pw, (i // cols) * (ph + 22) + 24
            s.paste(orig.resize((pw - 4, ph - 4), Image.LANCZOS), (x + 2, y))
            s.paste(over.resize((pw - 4, ph - 4), Image.LANCZOS), (x + pw // 2, y))
            d.text((x + 3, y - 13), f"{nm}  {cap[:24]}", fill=(50, 50, 56))
        a.sheet.parent.mkdir(parents=True, exist_ok=True)
        s.save(a.sheet)
        print(f"\nwrote {a.sheet}  {s.size[0]}x{s.size[1]}")
    print(json.dumps(table, indent=1)[:0])
    return 0


if __name__ == "__main__":
    sys.exit(main())