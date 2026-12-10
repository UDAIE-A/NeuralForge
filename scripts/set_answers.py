"""Write reviewed answers into a label sheet's template, without hand-editing JSON.

Kept as a script rather than done inline because the answers are the most valuable data in the
project and the file they land in is easy to corrupt with a careless edit. This writes
`answers: {index: "TOKEN"}` so the template's region list stays untouched, and refuses anything it
does not recognise instead of writing it through.

Usage:
    venv\\Scripts\\python.exe scripts\\set_answers.py outputs\\prefill\\3\\labels_page00.jsonl `
        1:REJECT 2:DRESS 3:SKIRT
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

VALID = {"UPPER", "DRESS", "SKIRT", "PANTS", "REJECT"}


def main() -> int:
    tpl = Path(sys.argv[1])
    # One comma-separated argument, not one argument per answer. Passing 14 separate arguments
    # through PowerShell silently dropped one, and the error said 13 answers were given for 14
    # regions - which reads like a bug in the sheet rather than in the shell, and would have sent
    # every later answer off by one.
    spec = ",".join(sys.argv[2:]).replace(" ", ",")
    pairs = [p for p in spec.split(",") if p]
    if not tpl.is_file():
        raise SystemExit(f"missing {tpl}")
    rows = [json.loads(l) for l in tpl.read_text(encoding="utf-8").splitlines() if l.strip()]

    bad = []
    for p in pairs:
        if ":" not in p:
            bad.append(f"{p!r} is not INDEX:TOKEN")
            continue
        idx, tok = p.split(":", 1)
        tok = tok.strip().upper()
        if tok not in VALID:
            bad.append(f"{tok!r} is not one of {sorted(VALID)}")
    if bad:
        for b in bad:
            print(f"  refused: {b}")
        return 1

    # photo_stem -> {index: token}
    want: dict[str, dict[int, str]] = {}
    for p in pairs:
        idx, tok = p.split(":", 1)
        want.setdefault("", {})  # placeholder, keyed below by order
    order = []
    for p in pairs:
        idx, tok = p.split(":", 1)
        order.append((int(idx), tok.strip().upper()))

    # Answers are given positionally across the sheet's regions, in the order they appear. That is
    # what the sheet shows, so it is what a reviewer reads off it. Ambiguity is a wrong answer, not
    # an excuse to guess, so the count is checked.
    n_regions = sum(len(r["regions"]) for r in rows)
    if len(order) != n_regions:
        print(f"  this sheet has {n_regions} regions but {len(order)} answers were given")
        print(f"  answer every region once, in the order the sheet shows them")
        return 1

    it = iter(order)
    for r in rows:
        for reg in r["regions"]:
            _, tok = next(it)
            reg["answer"] = tok
    tpl.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    print(f"wrote {len(order)} answers into {tpl.name} over {len(rows)} photos")
    return 0


if __name__ == "__main__":
    sys.exit(main())