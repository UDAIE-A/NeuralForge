"""Leave-one-subject-out: train on two people, test on the third. All three folds.

Why this and not another split
------------------------------
Every number so far came from ONE fold: train on subjects 1 and 3, test on subject 2. A single fold
cannot distinguish a real effect from an unlucky partition, and two earlier measurements on
different splits disagreed by enough to matter (+0.040 on one, +0.022 on another). Three folds give
a mean and, more usefully, a SPREAD - which is the first honest statement of how much this metric
moves when the test subject changes.

Each fold is a separate training run from stock weights. Nothing is warm-started, because the whole
question is whether a model that has never seen a person can name garments on them.

Reported per fold and in aggregate:
  * TEST mIoU - the cross-subject figure
  * the val-minus-test gap - a gap that grows means the model is fitting people, not garments
  * stock parser on the SAME fold - the only fair baseline, since the stock parser trained on none
    of this data and any previous fine-tune trained on photos that are now somebody's test set

Usage:
    venv\\Scripts\\python.exe scripts\\loso_segformer.py --epochs 8 --patience 3

Note on naming: the model measured here is **VisionForge** (`visionforge/`), the garment vision
model. `neuralforge/` in this repository is an unrelated 1.06M-parameter text model.
"""
from __future__ import annotations

import argparse
import json
import statistics
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

# subject label -> (the stores holding that subject's reviewed labels, substrings that identify them)
#
# The substrings are NOT the subject labels. The first version passed `--holdout s1` against stores
# named `outputs/prefill/1`, and "s1" is not a substring of any of them, so the holdout silently
# matched nothing: the fold built with train 87 / val 36 / **test 0** and began training anyway. A
# fold with no test set is not a cross-subject measurement, it is a same-subject one wearing a
# cross-subject label. `build_mixed_dataset.py` now refuses that case, and the substrings here are
# the directory names that actually appear in the paths.
SUBJECTS = {
    "s1": (["outputs/prefill/1", "outputs/prefill_loose/1"], ["prefill/1", "prefill_loose/1"]),
    "s2": (["outputs/annotations"], ["annotations"]),
    "s3": (["outputs/prefill/3", "outputs/prefill_loose/3"], ["prefill/3", "prefill_loose/3"]),
}
ALL_STORES = [s for v, _ in SUBJECTS.values() for s in v]


def run(cmd: list[str]) -> None:
    p = subprocess.run([sys.executable] + cmd, cwd=str(ROOT), capture_output=True, text=True)
    if p.returncode != 0:
        print(p.stdout[-3000:])
        print(p.stderr[-2000:])
        raise SystemExit(f"step failed: {' '.join(cmd[1:3])}")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--epochs", type=int, default=8)
    ap.add_argument("--patience", type=int, default=3)
    ap.add_argument("--skip-stock", action="store_true")
    ap.add_argument("--out", type=Path, default=ROOT / "outputs" / "loso")
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)

    results: dict[str, dict] = {}
    for held in SUBJECTS:
        tag = f"holdout_{held}"
        data = a.out / f"data_{tag}"
        out = ROOT / "checkpoints" / f"segformer-{tag}"
        stores = [str(ROOT / s) for s in ALL_STORES]
        hold = ",".join(SUBJECTS[held][1])
        print(f"\n{'=' * 72}\nFOLD {tag}: train on {', '.join(k for k in SUBJECTS if k != held)}"
              f"   test on {held}   (holdout substrings: {hold})")
        run(["scripts/build_mixed_dataset.py", "--holdout", hold, "--out", str(data)]
            + [x for s in stores for x in ("--store", s)])

        # Verify the fold is a fold before spending GPU hours on it.
        sp = json.loads((data / "split.json").read_text(encoding="utf-8"))
        if not sp.get("test"):
            raise SystemExit(f"fold {tag} has an EMPTY test split - the holdout substrings {hold!r} "
                             f"matched no store. Refusing to train and call it cross-subject.")
        print(f"  fold check: train {len(sp['train'])}  val {len(sp['val'])}  "
              f"test {len(sp['test'])}  <- OK")

        run(["scripts/finetune_segformer.py", "--data", str(data), "--out", str(out),
             "--epochs", str(a.epochs), "--patience", str(a.patience)])

        rep = json.loads((out / "test_report.json").read_text(encoding="utf-8"))
        entry = {"n_test": rep["n_test"], "n_val": rep["n_val"],
                 "val": rep["val"]["miou"], "test": rep["test"]["miou"],
                 "per_class_test": {r["name"]: r["iou"] for r in rep["test"]["per_class"]}}

        if not a.skip_stock:
            st = a.out / f"stock_{tag}"
            run(["scripts/finetune_segformer.py", "--data", str(data), "--eval-only",
                 "--eval-ckpt", str(ROOT / "checkpoints" / "segformer-clothes"), "--out", str(st)])
            srep = json.loads((st / "test_report.json").read_text(encoding="utf-8"))
            entry["stock_test"] = srep["test"]["miou"]
            entry["stock_per_class_test"] = {r["name"]: r["iou"]
                                              for r in srep["test"]["per_class"]}
        results[tag] = entry
        print(f"  val {entry['val']:.4f}   TEST {entry['test']:.4f} over {entry['n_test']} photos"
              + (f"   stock {entry['stock_test']:.4f}" if "stock_test" in entry else ""))

    (a.out / "loso.json").write_text(json.dumps(results, indent=2), encoding="utf-8")

    print(f"\n{'=' * 72}\nLEAVE-ONE-SUBJECT-OUT SUMMARY")
    print(f"  {'fold':<14}{'n_test':>7}{'val':>9}{'TEST':>9}{'stock':>9}{'gain':>9}{'gap':>8}")
    tests, stocks = [], []
    for tag, e in results.items():
        gain = e["test"] - e["stock_test"] if "stock_test" in e else float("nan")
        gap = e["val"] - e["test"]
        if "stock_test" in e:
            stocks.append(e["stock_test"])
        tests.append(e["test"])
        print(f"  {tag:<14}{e['n_test']:>7}{e['val']:>9.4f}{e['test']:>9.4f}"
              f"{e.get('stock_test', float('nan')):>9.4f}{gain:>9.4f}{gap:>8.4f}")
    if tests:
        print(f"\n  TEST mIoU   mean {statistics.mean(tests):.4f}"
              f"   sd {statistics.pstdev(tests):.4f}"
              f"   range {min(tests):.4f}-{max(tests):.4f}")
    if stocks:
        print(f"  stock       mean {statistics.mean(stocks):.4f}")
        print(f"  gain        mean {statistics.mean(tests) - statistics.mean(stocks):+.4f}")
        print(f"\n  The spread is the point. A single fold could not tell whether a difference was real.")
        per = {}
        for tag, e in results.items():
            for k, v in e.get("per_class_test", {}).items():
                per.setdefault(k, []).append(v)
        print("\n  per class on the unseen person, mean over folds:")
        for k, v in per.items():
            sv = [results[t].get("stock_per_class_test", {}).get(k) for t in results]
            sv = [x for x in sv if x is not None]
            extra = f"   stock {statistics.mean(sv):.4f}" if sv else ""
            print(f"    {k:<16}{statistics.mean(v):.4f}{extra}")
    print(f"\nwrote {a.out / 'loso.json'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())