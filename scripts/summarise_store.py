"""Summarise any prefill / reviewed store: regions and PHOTOS per class.

PHOTOS is the number that matters. `build_seg_dataset.py` splits by photo, so a class with 40
regions spread over 4 photos cannot fill a validation fold - which is exactly how `pants` stayed at
one represented photo and kept the coverage gate closed.

Usage:
    venv\\Scripts\\python.exe scripts\\summarise_store.py outputs\\prefill_loose\\1
    venv\\Scripts\\python.exe scripts\\summarise_store.py outputs\\prefill_loose\\3 reviewed.jsonl
"""
from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CLASSES = ("upper_clothes", "dress", "skirt", "pants")
GARMENTS = {"upper_clothes", "dress", "skirt", "pants"}


def load(path: Path) -> list[dict]:
    return [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]


def show(tag: str, rows: list[dict], key: str = "regions", store_dir: Path | None = None) -> None:
    labelled = [r for r in rows if r.get(key)]
    regs = [(r, v) for r in labelled for v in r[key]]
    c = Counter(v["cls"] for _, v in regs)
    ph = Counter()
    for r in labelled:
        for k in {v["cls"] for v in r[key]} & GARMENTS:
            ph[k] += 1
    # Label with the path relative to outputs/, because two stores can share a leaf name -
    # prefill/1 and prefill_loose/1 are different subjects' data and both print as "1".
    if store_dir is not None:
        try:
            tag = str(store_dir.relative_to(ROOT / "outputs"))
        except ValueError:
            tag = str(store_dir)
    print(f"{tag}: {len(rows)} scanned, {len(labelled)} labelled, {len(regs)} regions")
    for k in CLASSES:
        print(f"    {k:<16}{c[k]:>5} regions  {ph[k]:>4} photos")
    short = [k for k in CLASSES if 0 < ph[k] < 3]
    zero = [k for k in CLASSES if ph[k] == 0]
    if zero:
        print(f"    NO PHOTOS AT ALL: {', '.join(zero)}")
    if short:
        print(f"    still under the 3-photo gate: {', '.join(short)}")
    print()


def main() -> int:
    if len(sys.argv) < 2:
        print(__doc__)
        return 1
    # `prefill.jsonl` stores model-proposed regions under "regions"; `reviewed.jsonl` stores the
    # reviewed ones under "labels". Reading the wrong key reported 0 regions on stores that had them.
    keys = {"prefill.jsonl": "regions", "reviewed.jsonl": "labels", "annotations.jsonl": "labels"}
    for arg in sys.argv[1:]:
        p = Path(arg)
        if p.is_dir():
            for name, key in keys.items():
                f = p / name
                if f.is_file():
                    show(f"{p.name}/{name}", load(f), key, p)
        elif p.is_file():
            show(p.parent.name + "/" + p.name, load(p), keys.get(p.name, "labels"), p.parent)
        else:
            print(f"missing {p}")
    return 0


if __name__ == "__main__":
    sys.exit(main())