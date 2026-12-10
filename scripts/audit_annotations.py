"""Is each human-annotated region actually on a garment, or does it bleed onto the background?

This is the check that matters before training, and it is the one thing a person placing labels
cannot reliably see from inside the page: a region can look right and still include a slice of wall,
because SAM's boundary is generous and the person named the region rather than drawing it.

It matters more than usual here, because including background is precisely how SegFormer got into
trouble on this wardrobe. Measured: `upper_clothes` covering a wall and a beach. If the ground
truth repeats that, a fine-tune learns the same mistake more confidently.

The measure is overlap with SegFormer's BODY classes - face, arms, legs, neck, hair - which were
measured reliable on this set even where its garment classes were not. A garment overlaps the body;
a patch of wall does not. So the fraction of a labelled region lying on the body is a real signal,
and it is computed from labels nobody has to trust blindly.

Usage:
    venv\\Scripts\\python.exe scripts\\audit_annotations.py
    venv\\Scripts\\python.exe scripts\\audit_annotations.py --threshold 0.5
    venv\\Scripts\\python.exe scripts\\audit_annotations.py --worst 8
"""
from __future__ import annotations

import argparse
import base64
import io
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
from progress import progress  # noqa: E402

# The person mask comes from Sapiens, NOT from SegFormer's body classes.
#
# The first version of this audit intersected each annotated region with SegFormer's body labels
# (face, arms, legs, neck, hair) and reported 0-1% on-body for all 73 regions - which reads as "every
# label is on a wall" and sent me looking for a labelling disaster that did not exist. The metric was
# wrong: a garment COVERS the body, so a dress overlaps almost none of the visible-skin classes by
# construction. SegFormer also has no reliable person mask on this wardrobe at all - that is the
# problem being solved in the first place.
#
# `body_mask()` from body_mask_sapiens is the right instrument: a body-part model, so it segments the
# person THROUGH the clothing, and its docstring states that clothing on the trunk is kept because a
# garment hanging off the body is still where the body is.
def person_mask(img: "Image.Image") -> np.ndarray:
    from body_mask_sapiens import body_mask

    return body_mask(img, device="cuda").astype(bool)
GARMENT_ID = {"upper_clothes": 4, "dress": 7, "skirt": 5, "pants": 6}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--annotations", type=Path, default=ROOT / "outputs" / "annotations")
    ap.add_argument("--photos", type=Path, default=None)
    ap.add_argument("--threshold", type=float, default=0.45,
                    help="below this share of the region on the body, it is suspect")
    ap.add_argument("--worst", type=int, default=8, help="render the N worst regions")
    a = ap.parse_args()
    from PIL import Image, ImageDraw

    from change_clothes import segment          # noqa: F401  (kept: same working size convention)
    from label_garments import WORK, work_size  # noqa: F401

    lf = a.annotations / "annotations.jsonl"
    rd = a.annotations / "regions"
    if not lf.is_file():
        print(f"missing {lf}")
        return 1
    rows = [json.loads(l) for l in lf.read_text(encoding="utf-8").splitlines() if l.strip()]
    man = a.annotations / "manifest.json"
    pdir = a.photos or (Path(json.loads(man.read_text(encoding="utf-8"))["photos_dir"])
                        if man.is_file() else None)
    if pdir is None or not pdir.is_dir():
        print("no photo folder - pass --photos")
        return 1

    per_cls: dict[str, list[float]] = defaultdict(list)
    per_photo: dict[str, list[float]] = defaultdict(list)
    rows_out: list[dict] = []
    suspects: list[dict] = []

    with progress("audit annotations", total=len(rows), photos=str(pdir)) as bar:
        for r in rows:
            labs = r.get("labels") or []
            rp = rd / f"{Path(r['photo']).stem}.json"
            pp = pdir / r["photo"]
            if not labs or not rp.is_file() or not pp.is_file():
                bar.tick(f"{r['photo']}: skipped")
                continue
            reg = json.loads(rp.read_text(encoding="utf-8"))
            by_box = {tuple(g["bbox"]): g for g in reg["regions"]}
            W, H = reg["work_px"]
            with Image.open(pp) as im:
                work = im.convert("RGB").resize((W, H), Image.LANCZOS)
            labels_map = person_mask(work)
            body = labels_map
            for v in labs:
                g = by_box.get(tuple(v["bbox"]))
                if g is None:
                    continue
                m = np.asarray(Image.open(io.BytesIO(base64.b64decode(g["mask"])))) > 127
                x0, y0 = v["bbox"][0], v["bbox"][1]
                sub = body[y0:y0 + m.shape[0], x0:x0 + m.shape[1]]
                if not m.any():
                    continue
                on_body = float((sub & m).sum()) / float(m.sum())
                per_cls[v["cls"]].append(on_body)
                per_photo[r["photo"]].append(on_body)
                rec = {"photo": r["photo"], "cls": v["cls"], "bbox": v["bbox"],
                       "area": int(m.sum()), "on_body": round(on_body, 4)}
                rows_out.append(rec)
                if on_body < a.threshold:
                    suspects.append(rec)
            bar.tick(f"{r['photo']}: {len(labs)} regions, "
                     f"min on-body {min(per_photo[r['photo']]):.0%}")
            # a garment that touches the person at all is plausible; the number is per region

    print(f"\n{'class':<16}{'regions':>8}{'median on-body':>16}{'below threshold':>17}")
    for k, v in sorted(per_cls.items(), key=lambda kv: -len(kv[1])):
        med = float(np.median(v))
        bad = sum(1 for x in v if x < a.threshold)
        print(f"  {k:<14}{len(v):>8}{med:>15.0%}{bad:>10} ({bad/len(v):.0%})")
    print(f"\nthreshold is {a.threshold:.0%} of the region lying on the person.")
    print("A garment legitimately hangs off the body, so this is not expected to be 100%.")
    print("Values near 0 are a labelled patch of wall, hair or background - the exact failure")
    print("SegFormer's garment classes had, and training on it would teach the same mistake.")

    print(f"\nper photo:")
    for k, v in sorted(per_photo.items(), key=lambda kv: min(kv[1])):
        print(f"  {k:<18}{min(v):>7.0%} min  {np.median(v):>6.0%} median")

    out = a.annotations / "audit.json"
    out.write_text(json.dumps({"threshold": a.threshold, "per_class":
                               {k: {"n": len(v), "median": round(float(np.median(v)), 4)}
                                for k, v in per_cls.items()},
                               "regions": rows_out, "suspects": suspects}, indent=2),
                   encoding="utf-8")
    print(f"\nwrote {out}   {len(suspects)} suspect regions")

    # Render the worst ones, cropped, so a judgement can be made rather than argued from a number.
    if a.worst and suspects:
        worst = sorted(suspects, key=lambda s: s["on_body"])[:a.worst]
        cell = 240
        cols = 4
        rown = (len(worst) + cols - 1) // cols
        ch = int(cell * 1.25)
        sheet = Image.new("RGB", (cols * cell, rown * (ch + 24) + 24), (250, 249, 246))
        d = ImageDraw.Draw(sheet)
        d.text((5, 5), f"annotated regions with the least of themselves on the person "
                       f"(threshold {a.threshold:.0%})", fill=(20, 20, 24))
        with progress("render worst regions", total=len(worst)) as bar:
            for i, s in enumerate(worst):
                pp = pdir / s["photo"]
                with Image.open(pp) as im:
                    src = im.convert("RGB")
                x0, y0, x1, y1 = s["bbox"]
                sw, sh = s["bbox"][2] - x0, s["bbox"][3] - y0
                crop = src.resize((sw, sh), Image.LANCZOS)
                reg = json.loads((rd / f"{Path(s['photo']).stem}.json").read_text(encoding="utf-8"))
                g = next((q for q in reg["regions"] if tuple(q["bbox"]) == tuple(s["bbox"])), None)
                if g is not None:
                    m = np.asarray(Image.open(io.BytesIO(
                        base64.b64decode(g["mask"])))) > 127
                    if m.shape[:2] == (crop.size[1], crop.size[0]):
                        ov = np.asarray(crop).astype(np.float32)
                        ov[m] = 0.45 * ov[m] + 0.55 * np.array([255, 40, 40])
                        crop = Image.fromarray(ov.astype(np.uint8))
                crop.thumbnail((cell - 6, ch - 6))
                gx, gy = (i % cols) * cell, (i // cols) * (ch + 24) + 22
                sheet.paste(crop, (gx + 3, gy))
                d.text((gx + 3, gy + ch - 2),
                       f"{s['photo'][-11:]} {s['cls'][:12]} {s['on_body']:.0%}",
                       fill=(50, 50, 56))
                bar.tick(f"{s['photo']} {s['cls']} {s['on_body']:.0%}")
        wp = a.annotations / "worst_regions.png"
        sheet.save(wp)
        print(f"wrote {wp}  {sheet.size[0]}x{sheet.size[1]}")
    return 0


if __name__ == "__main__":
    sys.exit(main())