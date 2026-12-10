"""Turn reviewed label answers into training rows, and record agreement honestly.

The division of labour this project settled on: the MASK comes from the model, which finds garments
at IoU 0.910 against human labels, and the NAME comes from a reviewer looking at the photo. That is
the expensive half of labelling removed, not the cheap half faked.

Three things are recorded rather than thrown away:

  * agreement - how often the reviewer kept the model's name. This is the honest measure of how good
    the naming is, and it is measured on a gated, high-confidence population, so it is an UPPER
    BOUND. Reporting it as the model's accuracy would overstate it, because the gate already threw
    away the cases the model was unsure about.
  * disagreement - kept as its own file. Those are the cases worth studying, and discarding them
    because they are inconvenient is how a model stops improving.
  * rejection with a reason - a region spanning two garments is not a label, and recording that is
    more useful than forcing it into a class.

Usage:
    venv\\Scripts\\python.exe scripts\\apply_label_answers.py --store outputs/prefill/3 --page 0
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

VALID = {"UPPER": "upper_clothes", "DRESS": "dress", "SKIRT": "skirt", "PANTS": "pants"}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--store", type=Path, required=True)
    ap.add_argument("--pages", type=int, nargs="*", default=None)
    a = ap.parse_args()

    tpls = sorted(a.store.glob("labels_page*.jsonl"))
    if a.pages:
        tpls = [t for t in tpls
                if int(t.stem.split("page")[-1]) in set(a.pages)]
    if not tpls:
        raise SystemExit(f"no answer sheets in {a.store}")

    out = a.store / "reviewed.jsonl"
    dis = a.store / "disagreements.jsonl"
    rej = a.store / "rejected.jsonl"
    rows, dis_rows, rej_rows = [], [], []
    agree = Counter()
    answered = unanswered = 0
    seen_photo: set[str] = set()
    dupes = 0

    for t in tpls:
        for line in t.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            r = json.loads(line)
            # One row per photo. A photo can appear on more than one sheet - a general page and a
            # skirt/pants-filtered page both qualify for it - and a duplicate row would count the same
            # photo twice in the split and in every class tally.
            #
            # LAST review wins. Sheets are written in name order, so `labels_page00_skirt-pants.jsonl`
            # is read after `labels_page00.jsonl`. That matters because reviewing a photo a second
            # time on a bigger, class-focused sheet usually improves the answer: photo_0061 was first
            # rejected as an unreadable pants-or-skirt, then resolved to PANTS once the sheet was
            # larger. Keeping the first review threw that away.
            dupes += 1 if r["photo"] in seen_photo else 0
            seen_photo.add(r["photo"])
            cache_p = a.store / "regions" / f"{Path(r['photo']).stem}.json"
            if not cache_p.is_file():
                continue
            kept, bad = [], []
            for reg in r["regions"]:
                ans = (reg.get("answer") or "").strip().upper()
                if not ans:
                    unanswered += 1
                    continue
                answered += 1
                if ans in ("REJECT", "X", "NO"):
                    rej_rows.append({**r, "rejected_region": reg})
                    continue
                cls = VALID.get(ans)
                if cls is None:
                    rej_rows.append({**r, "rejected_region": reg, "why": f"bad answer {ans!r}"})
                    continue
                agree["kept model name" if cls == reg["suggest"] else "corrected"] += 1
                if cls != reg["suggest"]:
                    dis_rows.append({"photo": r["photo"], "index": reg["index"],
                                     "model_said": reg["suggest"], "reviewer_said": cls,
                                     "bbox": reg["bbox"], "area": reg["area"]})
                kept.append({"cls": cls, "bbox": reg["bbox"], "area": reg["area"],
                             "model_suggested": reg["suggest"]})
            if kept:
                # replace any earlier row for this photo so the newest review is the one kept
                rows = [x for x in rows if x["photo"] != r["photo"]]
                rows.append({"photo": r["photo"], "path": r["path"], "work_px": r["work_px"],
                             "labels": kept, "subject": a.store.name,
                             "source": "model_mask_human_name", "saved": True})

    out.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    if dis_rows:
        dis.write_text("".join(json.dumps(r) + "\n" for r in dis_rows), encoding="utf-8")
    if rej_rows:
        rej.write_text("".join(json.dumps(r) + "\n" for r in rej_rows), encoding="utf-8")

    n = sum(agree.values())
    print(f"answers read      : {answered}  (unanswered {unanswered})")
    if dupes:
        print(f"duplicate photos skipped: {dupes}  (reviewed on more than one sheet)")
    print(f"photos with labels: {len(rows)}")
    print(f"regions kept      : {sum(len(r['labels']) for r in rows)}")
    print(f"rejected          : {len(rej_rows)}")
    if n:
        print(f"\nagreement with the model's name: {agree['kept model name']}/{n} "
              f"({agree['kept model name'] / n:.0%})")
        print("  UPPER BOUND. These are the regions that passed flip-agreement >= 0.90, so the")
        print("  uncertain predictions were already removed. This is not the model's accuracy.")
        print(f"\ncorrected {agree['corrected']} -> {dis}")
        by_cls = Counter(v["cls"] for r in rows for v in r["labels"])
        print("\nclass distribution of reviewed labels:")
        for k in VALID.values():
            print(f"  {k:<16}{by_cls[k]:>5}")
        ph = Counter()
        for r in rows:
            for k in {v["cls"] for v in r["labels"]}:
                ph[k] += 1
        print("photos per class (a split needs >= 3):")
        for k in VALID.values():
            print(f"  {k:<16}{ph[k]:>5}")
    print(f"\nwrote {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())