"""How good are the garment labels? Per class, with the evidence attached to the number.

Reviewing contact sheets by eye produced three confident judgements that turned out to be about
different things each time, so this measures instead: for every class, how much of its mask actually
lies on a plausible garment, using two independent signals that do not need a person in the loop.

    area       the label's share of the frame. A "skirt" at 0.02% is the parser failing, and a
               "skirt" at 30% may be a dress it could not separate.
    coherence  how much of the mask is in ONE connected piece, and whether that piece is solid. A
               garment is a connected region; a false positive on a book, a stethoscope or a necklace
               is small, thin and scattered. Measured on these photos: the 'bag' class fired on a
               croissant, a book, a pen and a phone - all of them slivers.
    person     whether the mask overlaps the person at all. A label that sits entirely on background
               or on a prop is not a garment whatever its shape says.

None of this proves correctness. It ranks classes by how much human review they need, which is what
decides whether a fine-tune is worth running and on which classes.

Usage:
    venv\\Scripts\\python.exe scripts\\review_garment_labels.py --photos C:/photos
    venv\\Scripts\\python.exe scripts\\review_garment_labels.py --photos C:/photos --render 8
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT))

from label_garments import GARMENTS, WORK, work_size  # noqa: E402
from progress import progress  # noqa: E402

EXTS = {".jpg", ".jpeg", ".png", ".webp"}
# The classes that decide garment fitting. The rest are context, not the target.
TARGET = {"upper_clothes", "dress", "skirt", "pants"}
BODY = {"face", "left_arm", "right_arm", "left_leg", "right_leg"}


def stats_for(mask: np.ndarray) -> dict:
    """(area share, components, largest share, mean distance from the mask's own edge)."""
    import cv2

    on = mask.astype(np.uint8)
    n = int(on.sum())
    if not n:
        return {"area": 0.0, "components": 0, "largest": 0.0, "solidity": 0.0}
    nl, lab, st, _ = cv2.connectedComponentsWithStats(on, 8)
    comps = nl - 1
    biggest = int(st[1:, cv2.CC_STAT_AREA].max())
    # solidity: area / convex hull area, per largest component. A garment is near-solid; a sliver on
    # a book or a chain of beads is not.
    k = int(np.argmax(st[1:, cv2.CC_STAT_AREA])) + 1
    comp = (lab == k).astype(np.uint8)
    cnts, _ = cv2.findContours(comp, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    hull = cv2.convexHull(max(cnts, key=cv2.contourArea)) if cnts else None
    ha = cv2.contourArea(hull) if hull is not None else 0.0
    return {"area": round(n / on.size, 5), "components": int(comps),
            "largest": round(biggest / n, 4),
            "solidity": round(float(comp.sum() / ha), 3) if ha > 0 else 0.0}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--photos", type=Path, required=True)
    ap.add_argument("--out", type=Path, default=ROOT / "outputs" / "garment_labels")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--render", type=int, default=0, metavar="N",
                    help="write the N worst instances of the worst class, for looking at")
    a = ap.parse_args()
    if not a.photos.is_dir():
        raise SystemExit(f"not a folder: {a.photos}")

    photos = sorted(p for p in a.photos.rglob("*") if p.suffix.lower() in EXTS and p.is_file())
    if a.limit:
        photos = photos[:a.limit]
    a.out.mkdir(parents=True, exist_ok=True)

    from change_clothes import segment
    from PIL import Image

    per: dict[str, list[dict]] = {}
    person_overlap: dict[str, list[float]] = {}
    print(f"progress -> outputs/progress/runs.jsonl   history: scripts/progress.py --history\n")

    with progress("review labels", total=len(photos), photos=str(a.photos)) as bar:
        for p in photos:
            with Image.open(p) as im:
                src = im.convert("RGB")
                w, h = work_size(*src.size, WORK)
                work = src.resize((w, h), Image.LANCZOS)
            lab = segment(work, "cuda")
            # The person, including HAIR. Omitting hair made every garment read as 0% "on person":
            # hair is 11% of the frame and lies directly under every garment, so intersecting with
            # a body-only mask returned almost nothing and every class got flagged OFF-PERSON. That
            # verdict was a bug in the check, not a finding about the labels - which is why every
            # class reported 0.00, including ones that are obviously right (photo_0001 is a navy
            # sweatshirt at 29.2% of frame, correctly labelled).
            person = np.isin(lab, [1, 2, 3, 11, 12, 13, 14, 15, 18])   # hat, hair, sunglasses, face, legs, arms, neck
            for cid, name in GARMENTS.items():
                m = np.asarray(lab) == cid
                if not m.any():
                    continue
                s = stats_for(m)
                s.update(photo=p.name, cls=name, cid=cid)
                s["on_person"] = round(float((m & person).sum() / m.sum()), 3)
                per.setdefault(name, []).append(s)
                person_overlap.setdefault(name, []).append(s["on_person"])
            bar.tick(f"{p.name} - {sum(1 for n in per)} classes so far")

    rows = []
    print(f"\n{'class':<16}{'n':>5}{'med area':>10}{'med comps':>11}{'med largest':>13}"
          f"{'med solid':>11}{'on person':>11}  verdict")
    for name, items in sorted(per.items(), key=lambda kv: -len(kv[1])):
        med = lambda k: float(np.median([i[k] for i in items]))  # noqa: E731
        med_a, med_c, med_l = med("area"), med("components"), med("largest")
        med_s, on_p = med("solidity"), med("on_person")
        thin = med_a < 0.01
        frag = med_c > 2 or med_l < 0.6
        offp = on_p < 0.5
        bad = sum([thin, frag, offp])
        verdict = ("ok" if bad == 0 else
                   "THIN - often a sliver, not a garment" if thin and not frag else
                   "FRAGMENTED - scattered pieces" if frag else
                   "OFF-PERSON - mostly not on the person" if offp else
                   "thin and fragmented")
        if name in TARGET and bad >= 2:
            verdict = "NEEDS RELABEL - " + verdict
        print(f"{name:<16}{len(items):>5}{med_a:>10.4f}{med_c:>11.1f}{med_l:>13.2f}"
              f"{med_s:>11.2f}{on_p:>11.2f}  {verdict}")
        rows.append({"class": name, "n": len(items), "median_area": med_a,
                     "median_components": med_c, "median_largest_share": med_l,
                     "median_solidity": med_s, "median_on_person": on_p,
                     "flags": {"thin": thin, "fragmented": frag, "off_person": offp},
                     "verdict": verdict, "is_target": name in TARGET})

    (a.out / "review.json").write_text(json.dumps(
        {"photos": len(photos), "classes": rows,
         "instances": {k: v for k, v in per.items()}}, indent=2), encoding="utf-8")
    print(f"\nwrote {a.out/'review.json'}")

    # a clean training subset is defined by these flags, not by opinion
    if a.render:
        worst = max((r for r in rows if r["is_target"]),
                    key=lambda r: r["flags"]["thin"] + r["flags"]["fragmented"]
                    + r["flags"]["off_person"], default=None)
        if worst:
            name = worst["class"]
            bad = [i for i in per[name]
                   if i["area"] < 0.01 or i["components"] > 2 or i["largest"] < 0.6
                   or i["on_person"] < 0.5][:a.render]
            from PIL import ImageDraw

            cell = 170
            d2 = a.out / "worst"
            d2.mkdir(exist_ok=True)
            with progress(f"render worst {name}", total=len(bad)) as bar:
                for j, inst in enumerate(bad):
                    pp = a.photos / inst["photo"]
                    with Image.open(pp) as im:
                        t = im.convert("RGB")
                    from change_clothes import segment as _seg

                    w, h = work_size(*t.size, WORK)
                    lab2 = _seg(t.resize((w, h), Image.LANCZOS), "cuda")
                    m = np.asarray(lab2) == inst["cid"]
                    if not m.any():
                        bar.tick(inst["photo"])
                        continue
                    ys, xs = np.nonzero(m)
                    y0, y1, x0, x1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
                    pad = max(10, int(0.2 * max(y1 - y0, x1 - x0)))
                    crop = t.crop((int(max(0, x0 - pad) / w * t.size[0]),
                                   int(max(0, y0 - pad) / h * t.size[1]),
                                   int(min(w, x1 + pad) / w * t.size[0]),
                                   int(min(h, y1 + pad) / h * t.size[1])))
                    ov = np.asarray(crop).copy()
                    mm = np.asarray(Image.fromarray((m * 255).astype(np.uint8)).resize(
                        crop.size, Image.NEAREST)) > 127
                    ov[mm] = (0.4 * ov[mm] + 0.6 * np.array([255, 40, 40])).astype(np.uint8)
                    c = Image.fromarray(ov)
                    c.thumbnail((cell - 4, cell - 4))
                    s = Image.new("RGB", (cell, cell + 22), (250, 249, 246))
                    s.paste(c, (2, 16))
                    ImageDraw.Draw(s).text((3, 3), inst["photo"].replace(".jpg", "")[-9:],
                                           fill=(40, 40, 44))
                    s.save(d2 / f"{j:02d}_{inst['photo']}.png")
                    bar.tick(f"{inst['photo']} area {inst['area']:.3%} "
                             f"comps {inst['components']} on_person {inst['on_person']}")
            print(f"wrote {len(bad)} worst {name} instances to {d2} - "
                  f"if these are books and necklaces, the class needs relabelling")
    return 0


if __name__ == "__main__":
    sys.exit(main())