"""Rank the photos worth labelling: person present, and likely to contain the missing classes.

Two things waste an afternoon if they are not checked first, and one of them was found the hard way -
photo_0013 turned out to be a flat-lay of books and sunglasses with nobody in it. It has regions, it
opens in the annotation tool, and it cannot contribute a single garment label.

    1. no person      -> nothing to label. Measured, not guessed, using Sapiens' body mask, which is
                         the one person detector in this repo that was verified on this wardrobe.
    2. wrong classes  -> the set is 82% `dress` with zero `pants`. The bottleneck is not labelling
                         speed, it is which photos get labelled, so the shortlist is ordered by the
                         classes that are missing rather than by filename.

The class hint comes from SegFormer, whose garment labels are unusable AS LABELS - measured on all 205
photos, it covers walls with `upper_clothes` and calls sleeves `pants`. It is used here only to
suggest where to LOOK, which is a far weaker claim than what a label is: every suggestion is a photo
to click on, and the person decides. If the hint is wrong the cost is a wasted minute, not a wrong
label in the training set.

Output: a ranked shortlist, and a rewritten manifest.json so the annotation page offers only photos
that can actually be labelled.

Usage:
    venv\\Scripts\\python.exe scripts\\shortlist_photos.py --photos C:/photos
    venv\\Scripts\\python.exe scripts\\shortlist_photos.py --photos C:/photos --apply --write-manifest
    venv\\Scripts\\python.exe scripts\\shortlist_photos.py --photos C:/photos --contact-sheet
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
from progress import progress  # noqa: E402

EXTS = {".jpg", ".jpeg", ".png", ".webp"}
WORK = 768
# The classes this project is short of, in the order they matter.
WANT = ("pants", "skirt", "upper_clothes")
# SegFormer ids for the classes we want more of, used ONLY as a "go and look here" hint.
HINT_ID = {6: "pants", 5: "skirt", 4: "upper_clothes", 7: "dress"}
MIN_PERSON_FRAC = 0.06      # Sapiens body mask smaller than this is not a person in the frame
MIN_GARMENT_PCT = 1.5       # a hint must claim at least this much of the frame to be worth a click
GOOD_PERSON_FRAC = 0.15     # below this the person is a selfie crop and there is little garment


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--photos", type=Path, required=True)
    ap.add_argument("--out", type=Path, default=ROOT / "outputs" / "annotations")
    ap.add_argument("--apply", action="store_true",
                    help="write the ranked shortlist to shortlist.json")
    ap.add_argument("--write-manifest", action="store_true",
                    help="rewrite the annotation manifest to offer only labellable photos")
    ap.add_argument("--contact-sheet", type=int, default=0,
                    help="render a sheet of the top N, so the ranking can be checked by eye")
    ap.add_argument("--cell", type=int, default=150)
    a = ap.parse_args()

    from PIL import Image, ImageDraw

    photos = sorted(p for p in a.photos.rglob("*") if p.suffix.lower() in EXTS and p.is_file())
    if not photos:
        print(f"no images under {a.photos}")
        return 1
    print(f"scanning {len(photos)} photos for a person and a garment hint")
    print(f"progress -> outputs/progress/runs.jsonl\n")

    from body_mask_sapiens import body_mask
    from change_clothes import segment

    rows: list[dict] = []
    with progress("shortlist scan", total=len(photos), photos=str(a.photos)) as bar:
        for p in photos:
            try:
                with Image.open(p) as im:
                    work = im.convert("RGB")
                    work = work.resize((WORK, max(1, round(WORK * work.size[1] / work.size[0]))),
                                       Image.LANCZOS)
                person = float(body_mask(work, device="cuda").mean())
            except Exception as e:
                rows.append({"photo": p.name, "person_frac": 0.0, "error": f"{type(e).__name__}: {e}"})
                bar.tick(f"{p.name}: person check FAILED {type(e).__name__}")
                continue
            hints: dict[str, float] = {}
            if person >= MIN_PERSON_FRAC:
                try:
                    lab = segment(work, "cuda")
                    for cid, name in HINT_ID.items():
                        pct = 100.0 * float((lab == cid).mean())
                        if pct >= MIN_GARMENT_PCT:
                            hints[name] = round(pct, 2)
                except Exception:
                    pass
            rows.append({"photo": p.name, "person_frac": round(person, 4), "hints": hints})
            bar.tick(f"{p.name}: person {person:.0%} of frame, hints "
                     + (" ".join(f"{k} {v:.0f}%" for k, v in hints.items()) or "none"))

    # REFUSE to write a scan that read nothing. A crashed GPU makes every photo fail, the scan
    # finishes in seconds instead of minutes, and writing that out destroys a good shortlist - which
    # is exactly what happened here: 205/205 failed, the run took 13s against a normal 9m12s, and the
    # empty result overwrote 46 labelled photos' worth of ranking.
    failed = [r for r in rows if "error" in r]
    if failed:
        sample = failed[0]["error"]
        print(f"\n{len(failed)} of {len(rows)} photos could not be read. Nothing was written.")
        print(f"  first failure: {sample}")
        if "cuda" in sample.lower() or "GPU" in sample:
            print("\n  That is a GPU problem, not a data problem - 'GPU is lost' needs a reboot.")
        print("  Fix it and re-run. A partial scan would silently mis-rank the shortlist.")
        return 3

    labellable = [r for r in rows if r["person_frac"] >= MIN_PERSON_FRAC and "error" not in r]
    no_person = [r for r in rows if r["person_frac"] < MIN_PERSON_FRAC and "error" not in r]
    print(f"\n{len(labellable)} photos have a person worth labelling")
    print(f"{len(no_person)} do not - books, sunglasses, flat-lays, scenery")
    print(f"{len([r for r in rows if 'error' in r])} could not be read")

    # Which wanted class is hinted where. This is the actionable part: it tells the labelling effort
    # where to go, which is the whole reason the set ended up 82% dress.
    supply: dict[str, list[str]] = defaultdict(list)
    for r in labellable:
        for k in r["hints"]:
            if k in WANT:
                supply[k].append(r["photo"])
    print(f"\nphotos hinting at each class we are short of:")
    for k in WANT:
        n = len(supply.get(k, []))
        flag = "  <-- none at all" if n == 0 else ""
        print(f"  {k:<16}{n:>4}{flag}")

    # Already labelled? Then it is not "next" - it is done, or it needs a correction pass. Including
    # it made photo_0001 rank 5th on a list meant for fresh photos.
    done: set[str] = set()
    lf = a.out / "annotations.jsonl"
    if lf.is_file():
        for line in lf.read_text(encoding="utf-8").splitlines():
            if line.strip():
                try:
                    r0 = json.loads(line)
                    if r0.get("labels"):
                        done.add(r0["photo"])
                except Exception:
                    pass
    fresh = [r for r in labellable if r["photo"] not in done]
    print(f"\n{len(done)} already labelled, {len(fresh)} fresh and labellable")

    # Rank: a wanted-class hint first, biggest first - but a person has to be a person. photo_0191
    # ranked first with a 2% body mask and a 56% garment hint, which is a selfie crop and a bad
    # SegFormer guess rather than a good target. So the person fraction is a gate, not a tiebreak.
    def rank(r):
        score = sum(r["hints"].get(k, 0) for k in WANT)
        small = r["person_frac"] < GOOD_PERSON_FRAC
        return (1 if small else 0, 0 if score else 1, -score, r["photo"])

    fresh.sort(key=rank)
    labellable = fresh
    print(f"\ntop 12 to label next:")
    for r in labellable[:12]:
        print(f"  {r['photo']:<18} person {r['person_frac']:>5.0%}  "
              + (" ".join(f"{k} {v:.0f}%" for k, v in r["hints"].items()) or "no garment hint"))

    if a.apply:
        p = a.out / "shortlist.json"
        if p.is_file():
            # keep the old one rather than clobbering it with a thinner scan
            backup = p.with_suffix(".prev.json")
            backup.write_text(p.read_text(encoding="utf-8"), encoding="utf-8")
            print(f"previous shortlist kept at {backup.name}")
        p.write_text(json.dumps(
            {"photos_dir": str(a.photos), "scanned": len(rows),
             "labellable": len(labellable), "no_person": [r["photo"] for r in no_person],
             "ranked": labellable, "supply": {k: len(v) for k, v in supply.items()},
             "already_labelled": sorted(done),
             "caveat": "hints are SegFormer's garment labels used ONLY to suggest where to look; "
                       "they are not labels. Measured unreliable on this wardrobe as labels: it "
                       "covers walls with upper_clothes."}, indent=2), encoding="utf-8")
        print(f"\nwrote {p}")

    if a.write_manifest:
        man = a.out / "manifest.json"
        # ONLY photos that have a regions file. The manifest is what the annotation page walks, and
        # a photo with no regions opens as an empty canvas where every click reports "no region
        # there" - which reads as "the tool is broken" rather than "this photo was never prepared".
        # That is exactly what happened: the manifest was rewritten to 151 ranked photos while only
        # 48 had been prepared, so the page opened on photo_0188 with nothing to click.
        prepared = {p.stem for p in (a.out / "regions").glob("*.json")} if (a.out / "regions").is_dir() else set()
        photos_list = [r["photo"] for r in labellable if Path(r["photo"]).stem in prepared]
        missing_regions = len(labellable) - len(photos_list)
        man.write_text(json.dumps(
            {"photos": photos_list, "photos_dir": str(a.photos),
             "classes": {v: k for k, v in
                         {"upper_clothes": 4, "dress": 7, "skirt": 5, "pants": 6}.items()},
             "work_px_max": 1024,
             "note": f"{len(photos_list)} prepared photos with a person, ranked by the classes this "
                     f"project is short of. {len(done)} already labelled; "
                     f"{len(no_person)} of {len(photos)} contain no person at all. "
                     f"{missing_regions} ranked photos still need SAM regions - run "
                     f"annotate_garments.py --from-shortlist to prepare them."},
            indent=2), encoding="utf-8")
        print(f"wrote {man}  ({len(photos_list)} photos that HAVE regions; "
              f"{missing_regions} ranked photos still need preparing)")

    if a.contact_sheet and labellable:
        pick = labellable[:a.contact_sheet]
        cols = 8
        cell = a.cell
        rown = (len(pick) + cols - 1) // cols
        s = Image.new("RGB", (cols * cell, rown * (cell + 26) + 24), (250, 249, 246))
        d = ImageDraw.Draw(s)
        d.text((5, 5), "shortlist, best first  -  the number is the person mask, the words are "
                       "SegFormer's garment HINT (not a label)", fill=(20, 20, 24))
        with progress("render shortlist", total=len(pick)) as bar:
            for i, r in enumerate(pick):
                with Image.open(a.photos / r["photo"]) as im:
                    t = im.convert("RGB")
                t.thumbnail((cell - 4, cell - 4))
                x, y = (i % cols) * cell, (i // cols) * (cell + 26) + 22
                s.paste(t, (x + 2, y))
                cap = " ".join(f"{k}" for k in r["hints"] if k in WANT) or "-"
                d.text((x + 3, y - 11), f"{r['photo'][-9:]} {r['person_frac']:.0%}",
                       fill=(40, 40, 44))
                d.text((x + 3, y + cell - 4), cap, fill=(90, 90, 96))
                bar.tick(r["photo"])
        sp = a.out / "shortlist.png"
        s.save(sp)
        print(f"wrote {sp}  {s.size[0]}x{s.size[1]}")
    return 0


if __name__ == "__main__":
    sys.exit(main())