"""Print a label template's photo order and region count, to answer against reliably.

Reading photo names off a contact sheet is how answers drift by one: a wrong order silently
mislabels every region after it, and nothing complains because the schema is satisfied. This prints
the ground truth of the order instead.

Usage:
    venv\\Scripts\\python.exe scripts\\sheet_order.py outputs\\prefill_loose\\1\\labels_page01.jsonl
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

p = Path(sys.argv[1])
rows = [json.loads(l) for l in p.read_text(encoding="utf-8").splitlines() if l.strip()]
print(f"{p.name}: {len(rows)} photos, {sum(len(r['regions']) for r in rows)} regions\n")
n = 0
for i, r in enumerate(rows):
    bits = []
    for reg in r["regions"]:
        n += 1
        bits.append(f"#{n} region {reg['index']} model said {reg['suggest']} "
                    f"area {reg['area']:,}")
    print(f"{i + 1:>2}. {r['photo']:<18} {' | '.join(bits)}")
print(f"\ntotal regions to answer: {n}")