"""The inspection feature as a service: measure, cache, serve, take notes.

    venv/Scripts/python.exe scripts/inspection.py            # build the cache from the CLI
    venv/Scripts/python.exe scripts/inspection.py --sapiens   # measure the body instead
    venv/Scripts/python.exe scripts/inspection.py --waist-frac 0.75 --half-band 0.12

Split out of the original throwaway server so the web UI and the command line read the same
cache and the same notes, and so there is exactly one place where a photo becomes a number.

The thresholds are the interesting part. `measure()` takes them as arguments rather than reading
module constants, which means a person looking at a photo can move one and watch which other
photos change. That is a much better way to settle a judgement call than reasoning about it in
the abstract - WAIST_FRAC = 0.68 was itself measured off one photo, and `photo_0026` is the
evidence that it does not hold everywhere.

Notes are appended to `outputs/inspect/notes.jsonl`, one JSON object per line, never rewritten.
A person who can see the photo is the one who can say why the number is wrong, and that is worth
more than another round of guessing from the numbers alone.
"""

from __future__ import annotations

import argparse
import json
import math
import threading
import time
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "outputs" / "inspect"
ANALYSIS = ROOT / "outputs" / "train_analysis"
CACHE = OUT / "index.json"
NOTES = OUT / "notes.jsonl"

# The tuned defaults, mirrored here so the UI can show a slider's resting position without
# importing the measurement module. Kept in step with body_metrics by test_inspection.
DEFAULTS = {"waist_frac": 0.68, "half_band": 0.07, "plateau_tol": 0.01, "foreshorten_min": 0.45}
RANGES = {                       # (min, max, step) - the slider bounds
    "waist_frac": (0.40, 0.92, 0.005),
    "half_band": (0.02, 0.22, 0.005),
    "plateau_tol": (0.002, 0.06, 0.001),
    "foreshorten_min": (0.15, 0.95, 0.01),
}

STATE: dict = {"busy": False, "error": "", "built": 0.0, "parser": "segformer",
               "target": "fit", "thresholds": dict(DEFAULTS)}
LOCK = threading.Lock()


def clean_thresholds(raw: dict | None) -> dict:
    """Clamp and drop anything unrecognised, so a bad slider cannot produce a bad measurement."""
    out = dict(DEFAULTS)
    for key, (lo, hi, _) in RANGES.items():
        v = (raw or {}).get(key)
        if v is None or isinstance(v, bool):
            continue
        try:
            f = float(v)
        except (TypeError, ValueError):
            continue
        # NaN survives min()/max() untouched - max(lo, nan) returns nan on most builds - and an
        # infinite value clamps to the far end, which would look like a deliberate choice.
        if not math.isfinite(f):
            continue
        out[key] = min(hi, max(lo, f))
    return out


def summarise(p) -> dict:
    """One photo as the grid wants it: enough to triage without opening it."""
    return {"name": p.name, "target": p.target, "worst": p.worst, "shape": p.shape,
            "short": p.short, "n": len(p.failures),
            "failures": [{"code": f.code, "detail": f.detail, "frac": f.frac,
                          "severity": f.severity} for f in p.failures],
            "usable": bool(p.m.get("usable")),
            "waist_over_hip": p.m.get("waist_over_hip"),
            "shoulder_over_hip": p.m.get("shoulder_over_hip"),
            "waist_over_hip_range": p.m.get("waist_over_hip_range"),
            "foreshorten": p.m.get("foreshorten"),
            "mirror": p.m.get("repaired_mirror"),
            "band_edge": p.m.get("waist_band_edge"), "edge_side": p.m.get("waist_edge_side"),
            "rule": p.rule, "thresholds": p.thresholds,
            "fr": {k: p.m.get(k) for k in
                   ("shoulder", "waist", "hip", "shoulder_frac", "waist_frac", "hip_frac",
                    "waist_spread", "waist_plateau", "waist_plateau_frac", "torso_span")},
            "img": f"/inspect/img/{p.name}_{p.target}.png"}


def build(parser: str = "segformer", target: str = "fit", device: str = "cpu",
          thresholds: dict | None = None, analysis: Path | None = None,
          progress=None) -> dict:
    """Measure everything, draw every photo, write the cache. Never raises; errors land in STATE.

    Runs under a lock and records what it is doing, because the UI polls this while it works and a
    request arriving mid-build should wait rather than read a half-written cache.
    """
    with LOCK:
        STATE["busy"] = True
        STATE["error"] = ""
    try:
        import inspect_failures as ifx  # noqa: PLC0415  (numpy/PIL, and the renderer)

        th = clean_thresholds(thresholds)
        src_root = Path(analysis or ANALYSIS)
        photos = ifx.build(src_root, target, parser, device, th)
        OUT.mkdir(parents=True, exist_ok=True)
        for i, p in enumerate(photos):
            ifx.render(p, OUT / f"{p.name}_{p.target}.png")
            if progress:
                progress(i + 1, len(photos), p.name)
        ifx.contact_sheet(photos, OUT / "index.png")
        data = {"photos": [summarise(p) for p in photos], "parser": parser, "target": target,
                "thresholds": th, "built": time.time()}
        CACHE.write_text(json.dumps(data, indent=1), encoding="utf-8")
        STATE.update(busy=False, built=time.time(), parser=parser, target=target, thresholds=th)
        return data
    except Exception:                                   # noqa: BLE001 - surfaced to the UI
        STATE.update(busy=False, error=traceback.format_exc(limit=4))
        raise
    finally:
        with LOCK:
            STATE["busy"] = False


def cached() -> dict | None:
    if CACHE.exists():
        try:
            return json.loads(CACHE.read_text(encoding="utf-8"))
        except ValueError:
            return None
    return None


def photo(name: str) -> dict | None:
    data = cached()
    if not data:
        return None
    return next((p for p in data["photos"] if p["name"] == name), None)


def all_notes() -> list[dict]:
    if not NOTES.exists():
        return []
    out = []
    for line in NOTES.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        try:
            out.append(json.loads(line))
        except ValueError:
            continue
    return out


def notes_for(name: str) -> list[dict]:
    return [n for n in all_notes() if n.get("photo") == name]


def add_note(name: str, text: str, target: str | None = None,
             thresholds: dict | None = None) -> dict:
    """Append one note. Never rewrites the file, so notes cannot be lost by a later save."""
    text = str(text).strip()
    if not name or not text:
        raise ValueError("need a photo and a note")
    row = {"photo": str(name), "target": target, "note": text, "at": time.strftime("%Y-%m-%d %H:%M:%S"),
           "thresholds": clean_thresholds(thresholds) if thresholds else None,
           "waist_over_hip": (photo(name) or {}).get("waist_over_hip")}
    OUT.mkdir(parents=True, exist_ok=True)
    with NOTES.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(row) + "\n")
    return row


def start_build(parser: str, target: str, device: str, thresholds: dict | None) -> dict:
    """Kick a build off in the background, refusing to start a second one."""
    if STATE["busy"]:
        return {"started": False, "why": "already measuring"}
    th = clean_thresholds(thresholds)

    def run() -> None:
        try:
            build(parser, target, device, th)
        except Exception:                               # noqa: BLE001 - recorded in STATE
            pass

    threading.Thread(target=run, daemon=True).start()
    return {"started": True, "thresholds": th}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--analysis", type=Path, default=ANALYSIS)
    ap.add_argument("--parser", choices=["segformer", "sapiens"], default="segformer")
    ap.add_argument("--target", choices=["fit", "body"], default="fit")
    ap.add_argument("--device", choices=["auto", "cuda", "cpu"], default="cpu")
    for key in DEFAULTS:
        ap.add_argument(f"--{key.replace('_', '-')}", type=float, default=None,
                        help=f"override the {key} threshold (default {DEFAULTS[key]})")
    args = ap.parse_args()

    th = clean_thresholds({k: getattr(args, k) for k in DEFAULTS
                           if getattr(args, k, None) is not None})
    moved = {k: v for k, v in th.items() if v != DEFAULTS[k]}
    if moved:
        print(f"thresholds changed from the tuned defaults: {moved}")

    data = build(args.parser, args.target, args.device, th, args.analysis,
                 progress=lambda i, n, name: print(f"  {i}/{n} {name}", end="\r", flush=True))
    print()
    photos = data["photos"]
    counts: dict = {}
    for p in photos:
        counts[p["worst"]] = counts.get(p["worst"], 0) + 1
    print(f"{len(photos)} photos  " + "  ".join(f"{v} {k}" for k, v in sorted(counts.items())))
    codes: dict = {}
    for p in photos:
        for f in p["failures"]:
            codes[f["code"]] = codes.get(f["code"], 0) + 1
    for code, n in sorted(codes.items(), key=lambda kv: -kv[1]):
        print(f"  {code:<14}{n}")
    print(f"\ncache {CACHE}\nimages {OUT}\nnotes  {NOTES}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
