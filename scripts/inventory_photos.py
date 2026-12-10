"""Inventory a photo folder before spending a GPU minute on it.

Cheap questions, answered first, because each one has invalidated work here before:
  * how many are actually decodable? (a truncated or HEIC-as-JPG file costs a run to discover)
  * how many are byte-identical duplicates? (phone bursts, re-saves)
  * how big are they? resolution drives cost directly - the engine resizes to a megapixel anyway,
    so 3024x4032 costs the same as 1440x1920 and buying resolution changes nothing
  * are they one subject or many? the body-measurement work is blocked on exactly this
  * is there anything to remove? a set with no removable object cannot train a removal model

Usage:
    venv\\Scripts\\python.exe scripts\\inventory_photos.py --photos C:\\photos
    venv\\Scripts\\python.exe scripts\\inventory_photos.py --photos C:\\photos --contact-sheet
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT))

EXTS = {".jpg", ".jpeg", ".png", ".webp", ".heic", ".bmp"}


def _faces(gray) -> list:
    """Frontal faces in a small greyscale image. Best-effort: absent OpenCV data, say so."""
    import cv2

    xml = Path(cv2.data.haarcascades) / "haarcascade_frontalface_default.xml"
    if not xml.is_file():
        raise FileNotFoundError(f"OpenCV ships no cascade at {xml}")
    cache = _faces.cache
    if xml not in cache:
        c = cv2.CascadeClassifier(str(xml))
        if c.empty():
            raise RuntimeError(f"cascade at {xml} would not load")
        cache[xml] = c
    return cache[xml].detectMultiScale(np.asarray(gray), 1.15, 4)


_faces.cache: dict = {}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--photos", type=Path, required=True)
    ap.add_argument("--out", type=Path, default=ROOT / "outputs" / "inventory")
    ap.add_argument("--contact-sheet", action="store_true",
                    help="write a grid of every photo, so the set can be looked at")
    ap.add_argument("--sheet-cols", type=int, default=10)
    ap.add_argument("--sheet-cell", type=int, default=150)
    a = ap.parse_args()
    if not a.photos.is_dir():
        raise SystemExit(f"not a folder: {a.photos}")
    a.out.mkdir(parents=True, exist_ok=True)

    files = sorted(p for p in a.photos.rglob("*") if p.suffix.lower() in EXTS and p.is_file())
    if not files:
        raise SystemExit(f"no images under {a.photos}")
    print(f"{len(files)} files under {a.photos}\n")

    import numpy as np
    from PIL import Image

    from progress import progress

    rows: list[dict] = []
    bad: list[str] = []
    print(f"progress record -> outputs/progress/runs.jsonl   history: scripts/progress.py --history\n")
    with progress("inventory: decode + hash", total=len(files), photos=str(a.photos)) as bar:
        for p in files:
            r: dict = {"name": p.name, "bytes": p.stat().st_size}
            try:
                with Image.open(p) as im:
                    im.load()                  # forces the decode, so truncation shows up here
                    r.update(size=list(im.size), mode=im.mode, decodable=True)
            except Exception as e:
                r.update(decodable=False, error=f"{type(e).__name__}: {e}")
                bad.append(p.name)
                bar.tick(f"{p.name} WILL NOT DECODE: {type(e).__name__}")
                continue
            rows.append(r)
            bar.tick(f"{p.name} {im.size[0]}x{im.size[1]} {r['bytes']/1024:.0f}KB")

    # byte-identical duplicates
    dup_names: set[str] = set()
    with progress("inventory: md5 for duplicates", total=len(rows)) as bar:
        digests: dict[str, list[str]] = {}
        for r in rows:
            digests.setdefault(hashlib.md5((a.photos / r["name"]).read_bytes()).hexdigest(),
                               []).append(r["name"])
            bar.tick(r["name"])
        dupes = {h: v for h, v in digests.items() if len(v) > 1}
        dup_names = {n for v in dupes.values() for n in v}

    ok = [r for r in rows if r.get("decodable")]
    print(f"decodable       {len(ok)}/{len(rows)}")
    if bad:
        print(f"  NOT decodable: {', '.join(bad[:10])}" + (f" (+{len(bad)-10})" if len(bad) > 10 else ""))
    print(f"byte-identical  {len(dup_names)} files in {len(dupes)} duplicate groups")
    for v in list(dupes.values())[:5]:
        print(f"  {len(v)} copies: {', '.join(x[:40] for x in v[:4])}")

    if ok:
        sizes = Counter(tuple(r["size"]) for r in ok)
        modes = Counter(r["mode"] for r in ok)
        mp = [r["size"][0] * r["size"][1] / 1e6 for r in ok]
        print(f"\nresolutions     {len(sizes)} distinct")
        for s, n in sizes.most_common(8):
            print(f"  {n:>4} x {s[0]}x{s[1]}")
        print(f"  megapixels: min {min(mp):.1f}, median {sorted(mp)[len(mp)//2]:.1f}, max {max(mp):.1f}")
        print(f"colour modes    {dict(modes)}")
        ar = Counter(round(r['size'][0]/r['size'][1], 3) for r in ok)
        print(f"aspect ratios   {dict(ar.most_common(6))}")
        tot = sum(r["bytes"] for r in rows) / 2**30
        print(f"total size      {tot:.2f} GiB")

    # subject count: this is what blocks the body-measurement work, so measure it, don't assume
    print("\nsubject check (for the body-measurement work)")
    try:
        faces = multi = 0
        for r in ok:
            with Image.open(a.photos / r["name"]) as im:
                g = im.convert("L").resize((320, max(1, int(320 * im.size[1] / im.size[0]))))
            n = len(_faces(g))
            faces += 1 if n else 0
            multi += 1 if n > 1 else 0
        print(f"  {faces}/{len(ok)} have a detectable frontal face; {multi} have more than one.")
        print("  Note the total photo count is not the subject count. Three subjects x 200 photos is")
        print("  still three subjects, and a body-shape classifier needs many more than that.")
    except Exception as e:
        print(f"  skipped ({type(e).__name__}: {e})")
        print("  answer it from contact_sheet.png - a person count is a looking question, not a number")

    (a.out / "inventory.json").write_text(json.dumps(
        {"folder": str(a.photos), "count": len(rows), "decodable": len(ok),
         "duplicates": sorted(dup_names), "not_decodable": bad,
         "rows": rows}, indent=2), encoding="utf-8")
    print(f"\nwrote {a.out/'inventory.json'}")

    if a.contact_sheet and ok:
        from PIL import ImageDraw

        cols, cell = a.sheet_cols, a.sheet_cell
        rowsn = (len(ok) + cols - 1) // cols
        s = Image.new("RGB", (cols * cell, rowsn * (cell + 14)), (250, 249, 246))
        d = ImageDraw.Draw(s)
        with progress("inventory: contact sheet", total=len(ok)) as bar:
            for i, r in enumerate(ok):
                try:
                    with Image.open(a.photos / r["name"]) as im:
                        t = im.convert("RGB").copy()
                    t.thumbnail((cell - 4, cell - 4))
                    x, y = (i % cols) * cell, (i // cols) * (cell + 14)
                    s.paste(t, (x + 2, y + 12))
                    d.text((x + 3, y + 1), r["name"].replace(".jpg", "")[-9:], fill=(40, 40, 44))
                except Exception:
                    pass
                bar.tick(r["name"])
        s.save(a.out / "contact_sheet.png")
        print(f"wrote {a.out/'contact_sheet.png'} ({s.size[0]}x{s.size[1]}) - "
              f"one person or many? that is answerable by looking")
    return 0


if __name__ == "__main__":
    sys.exit(main())