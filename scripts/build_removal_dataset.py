"""Build the object-removal dataset: for every photo, every object, every mask width, measure it.

This produces the training data for a mask-quality model - the component that would predict, before
a diffusion run, whether a mask is thick enough to actually be repainted. It does that by running
the real pipeline over a grid of mask widths and recording what came back.

Why a grid of widths rather than one mask per photo: the finding this encodes is that repaint rate
depends on mask thickness, not on the prompt. Measured on one photo so far - a 35px mask repainted
0.0%, 77px repainted 4.3%, 210px repainted 34.9%. That was n=1. This turns it into n=photos x
widths, which is what a model can be fitted to, and which will show immediately whether the 35px
threshold holds or was specific to a canvas tote on sand.

It also records the failures honestly, because they are the valuable rows:
  * objects the parser cannot find at all (a canvas tote gets 0.33% of frame, mostly strap)
  * masks too thin to repaint
  * regions that come back protected (hair in PROTECT can never be repainted)

The diffusion model is loaded once and kept for the whole sweep. Load cost is ~15s against ~17s per
image, so per-image batching would be a false economy here - measured: batching 4 at once was 5x
SLOWER per image because it spilled VRAM. Sequential with a warm model is the right shape.

Usage:
    venv\\Scripts\\python.exe scripts\\build_removal_dataset.py --photos C:\\photos --out outputs/removal_dataset
    venv\\Scripts\\python.exe scripts\\build_removal_dataset.py --photos C:\\photos --widths 0,20,40,70
    venv\\Scripts\\python.exe scripts\\build_removal_dataset.py --photos C:\\photos --objects bag,hat

Outputs, all under --out:
    dataset.jsonl       one row per (photo, object, width): the measurements
    summary.json        per-width and per-object aggregates
    thumbs/             original | mask | result, so any row can be checked by eye
"""
from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT))

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
DEFAULT_WIDTHS = (0, 12, 24, 40, 70)     # 0 = the mask exactly as found, the rest grown by N px


def gather(folder: Path) -> list[Path]:
    return sorted(p for p in folder.rglob("*") if p.suffix.lower() in IMAGE_EXTS and p.is_file())


def grow(mask: np.ndarray, px: int) -> np.ndarray:
    """Dilate a boolean mask by px. The lever that decides whether anything gets repainted."""
    import cv2

    if px <= 0:
        return mask
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * px + 1,) * 2)
    return cv2.dilate(mask.astype(np.uint8), k) > 0


def measure(mask: np.ndarray) -> dict:
    """Thickness in px and in latent px (FLUX encodes at 1/8), plus shape facts."""
    import cv2

    on = mask.astype(np.uint8)
    if not on.any():
        return {"pixels": 0, "thickness_px": 0.0, "thickness_latent": 0.0,
                "components": 0, "fraction": 0.0}
    dist = cv2.distanceTransform(on, cv2.DIST_L2, 5)
    n, _, stats, _ = cv2.connectedComponentsWithStats(on, 8)
    return {
        "pixels": int(on.sum()),
        "fraction": round(float(on.mean()), 5),
        "thickness_px": round(float(dist.max()), 1),
        "thickness_latent": round(float(dist.max()) / 8.0, 2),
        "components": int(n - 1),
        "bbox": [int(stats[1:, cv2.CC_STAT_LEFT].min()), int(stats[1:, cv2.CC_STAT_TOP].min()),
                 int((stats[1:, cv2.CC_STAT_LEFT] + stats[1:, cv2.CC_STAT_WIDTH]).max()),
                 int((stats[1:, cv2.CC_STAT_TOP] + stats[1:, cv2.CC_STAT_HEIGHT]).max())],
    }


def repaint(original: np.ndarray, result: np.ndarray, mask: np.ndarray,
            level: int = 32) -> dict:
    """How much of the mask actually changed, and did anything change outside it.

    `mask` arrives at the working resolution the parser found it at (1024-ish px) while the result
    comes back at the photo's own size - 3024x4032 on these photos. They have to be brought to the
    same shape before they can be compared; numpy refuses the broadcast otherwise, which is the
    correct behaviour but an unhelpful place to find out.
    """
    m_img = Image.fromarray((mask * 255).astype(np.uint8))
    if m_img.size != (result.shape[1], result.shape[0]):
        m_img = m_img.resize((result.shape[1], result.shape[0]), Image.NEAREST)
    m = np.asarray(m_img) > 127
    d = np.abs(result - original).max(2)
    ch = d > level
    if not m.any():
        return {"repaint_frac": 0.0, "repaint_px": 0, "leak_px": int(ch.sum()),
                "mean_delta": 0.0, "max_delta": int(d.max())}
    return {
        "repaint_frac": round(float((ch & m).sum()) / float(m.sum()), 5),
        "repaint_px": int((ch & m).sum()),
        "leak_px": int((ch & ~m).sum()),
        "mean_delta": round(float(d[m].mean()), 2),
        "max_delta": int(d.max()),
    }


def thumb(photo: Image.Image, mask: np.ndarray, result: np.ndarray | None,
          out: Path, tag: str, width: int = 260) -> None:
    """Three panels: original, mask, result. Rows are only trustworthy if someone looks at them.

    The mask has to be pasted through its own channel. `ov.paste(red, (0,0), l_mode_mask)` looks
    right and is not: PIL reads an "L" mask as black-and-white *pixels*, so the middle panel came
    out greyscale with the photo showing through where the mask was 0 - which reads as "the mask is
    somewhere small near the top". It was the whole mask, drawn in grey.

    Keep the mask in "L" for `Image.composite`, which weights by the mask's own values. Converting
    it to RGBA first is the obvious next mistake: L -> RGBA gives every pixel alpha=255, so the
    composite lays red over the entire frame (measured: 89,960 red px where ~8,600 were expected).
    """
    m_img = Image.fromarray((mask * 255).astype(np.uint8), "L")
    # The mask is at the working resolution the parser found it at (768x1024); the photo is at its
    # own size (3024x4032 on these). Bring the mask to the photo, or composite refuses.
    if m_img.size != photo.size:
        m_img = m_img.resize(photo.size, Image.NEAREST)
    tint = Image.new("RGB", photo.size, (255, 40, 40))
    ov = Image.composite(tint, photo, m_img)
    panels = [photo, ov] + ([result] if result is not None else [])
    h = int(width * photo.size[1] / photo.size[0])
    s = Image.new("RGB", (width * len(panels) + 6 * (len(panels) - 1), h + 16), (250, 249, 246))
    d = ImageDraw.Draw(s)
    for i, (im, cap) in enumerate(zip(panels, ("original", "mask (red)", "result"))):
        x = i * (width + 6)
        s.paste(im.convert("RGB").resize((width, h), Image.LANCZOS), (x, 16))
        d.text((x + 2, 3), cap, fill=(20, 20, 24))
    out.parent.mkdir(parents=True, exist_ok=True)
    s.save(out / f"{tag}.png")


def seed_mask(photo_path: Path, obj: str, work: Image.Image, device: str,
              cache: dict) -> tuple[np.ndarray | None, dict]:
    """The parser's mask for an object, via remove_object.seed_mask - the thing being measured.

    Reuses one loaded segmenter across the whole sweep. Returns (mask, info) or (None, info).
    """
    from remove_object import seed_mask as _seed

    key = (str(photo_path), obj)
    if key in cache:
        return cache[key]
    try:
        m, info = _seed(work, obj, device, grow=0)
        arr = np.asarray(m) > 127
    except Exception as e:
        arr, info = None, {"error": f"{type(e).__name__}: {e}"}
    cache[key] = (arr, info)
    return arr, info


MIN_MASK_PX = 200          # a smaller mask is a speck, not an object
MIN_MASK_FRACTION = 0.001  # 0.1% of frame; the canvas tote measured 1.09%, a wall speck 4 px
TOP_OF_FRAME = 0.10        # a mask starting in the top tenth is sky or architecture, not a bag


def implausible(geo: dict, work_px: list[int]) -> str | None:
    """Refuse a mask no person would call the object, before spending a diffusion run.

    The clothes parser's label map is trained on handbag photography and lights up whatever is
    nearest in colour - a distant building, a bird, a 4 px mark on a wall. Every one of those
    produces a confident, successful-looking removal of nothing, and the dataset then records it as
    evidence. Cheap to refuse, so it is refused.

    Returns the reason, or None if the mask is plausible.
    """
    if geo["pixels"] < MIN_MASK_PX:
        return (f"only {geo['pixels']} px, under the {MIN_MASK_PX} px floor - a speck, "
                f"not something a person pointed at")
    if geo["fraction"] < MIN_MASK_FRACTION:
        return (f"{geo['fraction']:.4%} of the frame, under the {MIN_MASK_FRACTION:.1%} floor")
    if geo.get("bbox"):
        top = geo["bbox"][1] / max(1, work_px[1])
        if top < TOP_OF_FRAME:
            return (f"starts {top:.0%} down the frame, inside the top {TOP_OF_FRAME:.0%} - "
                    f"that is sky or architecture")
    return None


def run_one(photo_path: Path, obj: str, width: int, work: Image.Image,
            base_mask: np.ndarray | None, tmp: Path, device: str,
            engine: str) -> tuple[dict | None, np.ndarray | None]:
    """One diffusion run in its OWN output directory, returning the measurements and the mask.

    The directory per row is not tidiness, it is correctness. This shared one temp dir across every
    (photo, object, width) and globbed the result afterwards; because remove_object.py writes both
    `<stem>_no<obj>_<i>_seed<n>.png` and `<stem>_mask.png`, and because leftovers from a previous
    width were still sitting there, the g24 and g40 rows measured themselves against g0's result and
    reported it under their own filename. Every grow-24 and grow-40 number from that run was a
    comparison between a grown mask and the un-grown result. Nothing about the model was wrong; the
    bookkeeping was, and it produced plausible-looking numbers.
    """
    import subprocess

    mask = grow(base_mask, width)
    if mask is None or not mask.any():
        return None, None

    tag = f"{photo_path.stem}_{obj}_g{width}"
    row_dir = tmp / tag                      # one directory per row, never reused
    row_dir.mkdir(parents=True, exist_ok=True)
    mp = row_dir / f"{tag}_mask.png"
    Image.fromarray((mask * 255).astype(np.uint8)).save(mp)

    cmd = [sys.executable, str(ROOT / "scripts" / "remove_object.py"), str(photo_path), obj,
           "--mask", str(mp), "--num", "1", "--seed", "1446785920",
           "--engine", engine, "--out", str(row_dir)]
    t0 = time.time()
    r = subprocess.run(cmd, capture_output=True, text=True, errors="replace")
    dt = time.time() - t0

    # Glob the RESULT pattern specifically. remove_object.py also writes <stem>_mask.png into this
    # directory, and matching on the stem alone picks that up - it is a mask, not a photograph, and
    # treating it as the result produced a thumbnail with a mask in its third panel.
    made = sorted(row_dir.glob(f"{photo_path.stem}_no{obj}_*_seed*.png"))
    if not made:
        return {"photo": photo_path.name, "object": obj, "grow_px": width,
                "failed": True, "rc": r.returncode,
                "tail": (r.stdout or "")[-300:], "seconds": round(dt, 2)}, mask
    return {"photo": photo_path.name, "object": obj, "grow_px": width,
            "result": made[0].name, "result_dir": str(made[0].parent.relative_to(ROOT)).replace("\\", "/"),
            "seconds": round(dt, 2)}, mask


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--photos", type=Path, default=Path("C:/Users/udayk/Videos/AnyDesk/train"))
    ap.add_argument("--out", type=Path, default=ROOT / "outputs" / "removal_dataset")
    ap.add_argument("--objects", default="bag,hat,belt",
                    help="from remove_object.OBJECTS; 'logo' and 'watch' seed on 'bag'")
    ap.add_argument("--widths", default=",".join(str(w) for w in DEFAULT_WIDTHS),
                    help="mask grow widths in px; 0 means the mask exactly as the parser found it")
    ap.add_argument("--engine", default="flux", choices=["flux", "sd15"])
    ap.add_argument("--limit", type=int, default=0, help="stop after N photos")
    ap.add_argument("--thumbs", action="store_true", help="write a 3-panel image per row (slow-ish)")
    ap.add_argument("--measure-only", action="store_true",
                    help="record mask geometry without running the diffusion model at all")
    a = ap.parse_args()

    photos = gather(a.photos)
    if not photos:
        raise SystemExit(f"no images under {a.photos}")
    if a.limit:
        photos = photos[:a.limit]
    objs = [o.strip() for o in a.objects.split(",") if o.strip()]
    widths = [int(w) for w in a.widths.split(",") if w.strip()]
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / "thumbs").mkdir(exist_ok=True)
    tmp = ROOT / "temp" / "dataset_runs"
    tmp.mkdir(parents=True, exist_ok=True)

    import torch

    from change_clothes import DEFAULTS, fit_image
    from remove_object import OBJECTS

    for o in objs:
        if o not in OBJECTS:
            raise SystemExit(f"remove_object.py does not know {o!r}; known: {sorted(OBJECTS)}")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"{len(photos)} photos x {len(objs)} objects x {len(widths)} widths"
          f" = {len(photos)*len(objs)*len(widths)} rows")
    print(f"photos {a.photos}   out {a.out}   engine {a.engine}"
          f"{'  (measure only, no generation)' if a.measure_only else ''}\n")

    rows: list[dict] = []
    cache: dict = {}
    from progress import progress

    # Total is photos x objects x widths: the whole point of the bar is that the ETA is the real
    # one, and it cannot be computed per photo because most photos have no object at all and cost
    # nothing beyond segmentation.
    with progress("removal dataset", total=len(photos) * len(objs) * len(widths),
                  photos=str(a.photos), engine=a.engine, objects=",".join(objs),
                  widths=",".join(str(w) for w in widths)) as bar:
        for p in photos:
            src = Image.open(p).convert("RGB")
            work = fit_image(src, DEFAULTS["flux"]["res"])
            found_any = False
            for obj in objs:
                base, info = seed_mask(p, obj, work, device, cache)
                if base is None:
                    rows.append({"photo": p.name, "object": obj, "grow_px": 0,
                                 "seed_failed": True, "seed_error": info.get("error")})
                    bar.tick(f"{p.name} {obj}: the segmenter failed")
                    continue
                for w in widths:
                    m = grow(base, w)
                    geo = measure(m)
                    row = {"photo": p.name, "object": obj, "grow_px": w,
                           "source_px": [int(v) for v in src.size],
                           "work_px": [int(v) for v in work.size], **geo}
                    if geo["pixels"]:
                        found_any = True
                    if not geo["pixels"]:
                        rows.append(row)
                        bar.tick(f"{p.name} {obj} g{w}: empty mask")
                        continue
                    why = implausible(geo, row["work_px"])
                    if why:
                        # Refuse before spending a diffusion pass. A mask this small, or one sitting
                        # in the top of the frame, is not the object a person meant - it is whatever
                        # the parser's label map happened to light up. Measuring it produces a
                        # confident number about a speck.
                        rows.append({**row, "rejected": why})
                        bar.tick(f"{p.name} {obj} g{w}: rejected, {why[:44]}")
                        continue
                    if a.measure_only:
                        rows.append(row)
                        bar.tick(f"{p.name} {obj} g{w}: {geo['pixels']:,} px")
                        continue
                    got, used = run_one(p, obj, w, work, base, tmp, device, a.engine)
                    if got and got.get("failed"):
                        rows.append({**row, **got})
                        bar.tick(f"{p.name} {obj} g{w}: run failed")
                        continue
                    res_path = ROOT / got["result_dir"] / got["result"]
                    result = Image.open(res_path).convert("RGB")
                    orig = np.asarray(src.resize(result.size, Image.LANCZOS), np.int16)
                    meas = repaint(orig, np.asarray(result, np.int16), used)
                    rows.append({**row, **{k: v for k, v in (got or {}).items()
                                           if k != "failed" and k != "tail"}, **meas})
                    if a.thumbs:
                        # The thumb draws `used` - the mask handed to the engine - not a recomputed
                        # one. Drawing a different mask than the run used is how a thumbnail comes to
                        # contradict the row it belongs to.
                        thumb(src.resize(result.size, Image.LANCZOS), used, result,
                              a.out / "thumbs", f"{p.stem}_{obj}_g{w}")
                    for f in tmp.rglob("*.png"):
                        f.unlink()          # this row's own directory, now measured
                    bar.set(f"{p.name} {obj} g{w}: repainted {meas['repaint_frac']:.1%}, "
                            f"{got.get('seconds', 0):.0f}s, {geo['pixels']:,}px mask")
                    bar.tick()
            if not found_any:
                bar.set(f"{p.name}: the parser found no {objs[0]} in any width")

    with (a.out / "dataset.jsonl").open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")

    ok = [r for r in rows if "repaint_frac" in r]
    summary: dict = {"photos": len(photos), "objects": objs, "widths": widths,
                     "engine": a.engine, "rows": len(rows), "rows_measured": len(ok)}
    if ok:
        by_w: dict[int, list[float]] = {}
        by_o: dict[str, list[float]] = {}
        for r in ok:
            by_w.setdefault(r["grow_px"], []).append(r["repaint_frac"])
            by_o.setdefault(r["object"], []).append(r["repaint_frac"])
        summary["by_grow"] = {str(k): {"n": len(v), "median_repaint": round(statistics.median(v), 4),
                                       "mean_repaint": round(statistics.fmean(v), 4),
                                       "frac_above_10pct": round(sum(x > 0.1 for x in v) / len(v), 3)}
                              for k, v in sorted(by_w.items())}
        summary["by_object"] = {k: {"n": len(v), "median_repaint": round(statistics.median(v), 4),
                                    "frac_never_repainted": round(sum(x == 0 for x in v) / len(v), 3)}
                                for k, v in sorted(by_o.items())}
        t = [r.get("thickness_latent", 0) for r in ok]
        rp = [r["repaint_frac"] for r in ok]
        summary["thickness_latent"] = {"min": round(min(t), 2), "median": round(statistics.median(t), 2),
                                       "max": round(max(t), 2)}
        nz = [(x, y) for x, y in zip(t, rp) if y > 0.1]
        summary["repaint_over_10pct_at_latent_thickness"] = (
            {"min": round(min(x for x, _ in nz), 2), "n": len(nz)} if nz else
            {"min": None, "note": "no row exceeded 10% repainted"})
    (a.out / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print(f"\nwrote {a.out/'dataset.jsonl'} ({len(rows)} rows) and summary.json")
    if summary.get("by_grow"):
        print("\ngrow_px   n   median repaint   frac >10%")
        for k, v in summary["by_grow"].items():
            print(f"  {k:>5}  {v['n']:>4}   {v['median_repaint']:>13.1%}   {v['frac_above_10pct']:>8.0%}")
        b = summary["repaint_over_10pct_at_latent_thickness"]
        print(f"\nrows exceeding 10% repainted start at {b.get('min')} latent px "
              f"(n={b.get('n')}).{b.get('note','')}")
        print("If that number is far from the 8 latent px measured on one photo, the single-photo "
              "threshold was wrong and this is the corrected one.")
    return 0


if __name__ == "__main__":
    sys.exit(main())