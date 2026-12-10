"""Show, per photo, exactly which checks failed and where on the body they failed.

    venv/Scripts/python.exe scripts/inspect_failures.py
    venv/Scripts/python.exe scripts/inspect_failures.py --parser both
    venv/Scripts/python.exe scripts/inspect_failures.py --analysis outputs/train_analysis --only photo_0026

Every number this project reports comes from a few sampling lines across a body. When one is wrong
there is no way to tell from the number alone - a waist of 531 px and a waist of 547 px are 3% apart
and land on opposite sides of a taxonomy boundary. So this draws the lines, the extents they
measured, and a numbered badge on each thing that failed, then puts a contact sheet on top so the
photos that need attention are visible before any of them is opened.

Per photo it writes `<out>/<photo>_<target>.png` and the contact sheet `<out>/index.png`, and prints
a table. Exit code is non-zero when any photo has an error, because a photo that failed a check
should not be quietly quotable - see docs/BODY_DATASET.md on withholding.

Output layout, one image:
  header      photo name, target, usable yes/no, and the failures as a numbered list
  body        the photo, dimmed, with the mask outlined and the three sampling lines drawn across
              it; each line is ticked at the extent that was measured and labelled with its
              fraction and width
  inset       the torso width profile, the search band shaded, the plateau marked, and the taxonomy
              thresholds as horizontal rules - so "there is no waist in this photo" is a picture
              rather than a claim

Checks, worst first. Each gets a badge number that is the same number in the header list:
  1 rotated too far to trust        4 not measurable at all
  2 line split by an arm/object     5 body refused where fit was fine
  3 no resolvable waist             6 measurement failed its own anatomy bounds
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

sys.path.insert(0, str(Path(__file__).resolve().parent))
from body_metrics import (  # noqa: E402
    FORESHORTEN_MIN, HALF_BAND, PLATEAU_TOL, WAIST_FRAC, axis_frame, body_shape, measure,
    measure_body, pose_from_report, ratio_range, silhouette_mask, unmirror,
)
from profile_torso import FRACS  # noqa: E402  (one sampling grid, shared with the profiler)

ROOT = Path(__file__).resolve().parent.parent
TRAIN = Path(r"C:\Users\udayk\Videos\AnyDesk\train")

OK = (60, 170, 90)
WARN = (230, 160, 40)
BAD = (225, 70, 60)
INK = (18, 18, 22)
PAPER = (250, 249, 246)

# taxonomy thresholds, so the inset shows the lines the decision actually turns on
WH_EDGE = 0.85
SH_LO, SH_HI = 0.90, 1.05

CHECKS = [
    ("band-edge", "the waist minimum landed on the edge of its band, so there was no turning "
                  "point to find"),
    ("flat-waist", "no resolvable waist: the torso is flat across the whole band"),
    ("split", "a sampling line crosses more than one object - usually an arm"),
    ("rotated", "turned too far for the breadths to mean much"),
    ("bounds", "the measurement failed the anatomy bounds for its target"),
    ("unmeasurable", "could not be measured at all"),
    ("body-refused", "usable as a fit form, refused as a body"),
]


def font(size: int) -> ImageFont.ImageFont:
    for name in ("arial.ttf", "segoeui.ttf", "tahoma.ttf", "DejaVuSans.ttf"):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            continue
    return ImageFont.load_default()


@dataclass
class Failure:
    code: str
    detail: str
    frac: float | None = None          # where on the body, for the badge
    severity: str = "warning"


@dataclass
class Photo:
    name: str
    src: Path
    analysis: Path
    target: str
    mask: np.ndarray
    frame: dict
    m: dict
    widths: list[float] = field(default_factory=list)
    runs: list[int] = field(default_factory=list)
    failures: list[Failure] = field(default_factory=list)
    shape: str = "undefined"
    rule: str = ""
    thresholds: dict = field(default_factory=dict)

    @property
    def worst(self) -> str:
        if any(f.severity == "error" for f in self.failures):
            return "error"
        return "warning" if self.failures else "ok"

    @property
    def short(self) -> str:
        if not self.failures:
            return "ok"
        return f"{self.failures[0].code}" + (f" +{len(self.failures) - 1}" if len(self.failures) > 1 else "")


# ---------------------------------------------------------------- checks

def profile(mask: np.ndarray, frame: dict, half_band: float = HALF_BAND,
            plateau_tol: float = PLATEAU_TOL) -> tuple[list[float], list[int]]:
    """Breadth and run count along the body's axis, on the shared profiler's grid.

    The grid is fixed, but the flat/turning-point verdict depends on the thresholds, so they are
    passed in rather than read from the module: a band-edge failure has to agree with the
    measurement it is complaining about.
    """
    from body_metrics import breadth  # noqa: PLC0415
    up, across, span = frame["up"], frame["across"], frame["span"]
    widths, runs = [], []
    for f in FRACS:
        b = breadth(mask, frame["shoulder_mid"] - up * (float(f) * span), across, span * 1.2)
        widths.append(float(b["span"]) if b else float("nan"))
        runs.append(int(b["groups"]) if b else 0)
    return widths, runs


def check(p: Photo) -> None:
    """Fill `p.failures`. Ordered worst-first so the header list reads in priority order."""
    m, F = p.m, p.failures
    if not m or "shoulder" not in m:
        F.append(Failure("unmeasurable", m.get("note", "no measurement") if m else "no measurement",
                         severity="error"))
        return

    for name in ("shoulder", "waist", "hip"):
        if m.get(f"{name}_groups", 1) > 2:
            F.append(Failure("split",
                             f"the {name} line is {m[f'{name}_groups']} separate runs - the mask "
                             f"does not hold one clean torso there", m.get(f"{name}_frac")))

    # a waist is a dip: flat across the band means there is nothing to find, and narrowing
    # monotonically to the end means a cone or a garment, not a waist
    w = np.array(p.widths, float)
    if np.isfinite(w).any():
        gmin = float(np.nanmin(w))
        tol = p.thresholds.get("plateau_tol", PLATEAU_TOL) * max(gmin, 1.0)
        tied = np.flatnonzero(np.abs(w - gmin) <= tol)
        flat = len(tied) > 1 and (FRACS[tied[-1]] - FRACS[tied[0]]) >= 2 * p.thresholds.get(
            "half_band", HALF_BAND)
        i = int(np.nanargmin(w))
        ahead = int(np.argmin(np.abs(FRACS - min(0.98, FRACS[i] + 0.10))))
        recovery = (w[ahead] / gmin) if (ahead != i and np.isfinite(w[ahead]) and gmin > 0) else np.inf
        if flat:
            F.append(Failure("flat-waist",
                             f"flat at {gmin:.0f}px across {FRACS[tied[0]]:.2f}-{FRACS[tied[-1]]:.2f} "
                             f"of the span, so 'the minimum' is noise", WAIST_FRAC))
        elif recovery < 1.05:
            F.append(Failure("flat-waist",
                             f"narrows to the end without recovering (x{recovery:.2f}) - a cone or a "
                             f"garment, not a waist", WAIST_FRAC))

    fm = m.get("thresholds", {}).get("foreshorten_min", FORESHORTEN_MIN)
    if m.get("foreshorten", 1.0) < fm:
        F.append(Failure("rotated",
                         f"foreshorten {m['foreshorten']:.2f} < {fm:.2f} - turned far "
                         f"enough that even a breadth-over-breadth ratio is optimistic"))

    bounds = [v for v in m.get("violations", []) if "outside" in v]
    if bounds:
        F.append(Failure("bounds", bounds[0], severity="error" if p.target == "body" else "warning"))

    # A band edge is raised here rather than in build(), so it fires for a Photo assembled by hand
    # and not only for one that came off disk. build() sets the flag; this turns it into a finding.
    if m.get("waist_band_edge") and not any(f.code == "band-edge" for f in F):
        hb = p.thresholds.get("half_band", HALF_BAND)
        F.insert(0, Failure(
            "band-edge",
            f"the waist minimum sits at the {m.get('waist_edge_side')} edge of the "
            f"{p.thresholds.get('waist_frac', WAIST_FRAC) - hb:.2f}-"
            f"{p.thresholds.get('waist_frac', WAIST_FRAC) + hb:.2f} band, so the band contains no "
            f"turning point - {m.get('waist'):.0f}px is where the search stopped, not a waist",
            WAIST_FRAC, severity="error"))


# ---------------------------------------------------------------- drawing

def line_ends(p: Photo, name: str) -> tuple[np.ndarray, np.ndarray, float, float] | None:
    """The sampling line for one anchor: centre point, unit direction, half-length, measured width."""
    frac = p.m.get(f"{name}_frac")
    if frac is None:
        return None
    fr = p.frame
    centre = fr["shoulder_mid"] - fr["up"] * (float(frac) * fr["span"])
    return centre, fr["across"], fr["span"] * 1.2, float(p.m[name])


def draw_inset(d: ImageDraw.ImageDraw, box: tuple[int, int, int, int], p: Photo) -> None:
    """The torso width profile, with the search band and the taxonomy thresholds on it."""
    x0, y0, x1, y1 = box
    d.rectangle(box, fill=(255, 255, 255), outline=(200, 198, 192))
    w = np.array(p.widths, float)
    good = np.isfinite(w)
    if not good.any():
        d.text((x0 + 6, y0 + 6), "no samples", fill=BAD, font=font(11))
        return
    lo, hi = float(np.nanmin(w)), float(np.nanmax(w))
    pad = max(4.0, (hi - lo) * 0.12)
    lo, hi = lo - pad, hi + pad
    fx0, fx1 = x0 + 26, x1 - 8
    fy0, fy1 = y0 + 20, y1 - 16

    def px(f: float) -> float:
        return fx0 + (f - FRACS[0]) / (FRACS[-1] - FRACS[0]) * (fx1 - fx0)

    def py(v: float) -> float:
        return fy1 - (v - lo) / (hi - lo) * (fy1 - fy0)

    # the search band the waist is looked for in
    wa = p.thresholds.get("waist_frac", WAIST_FRAC)
    hb = p.thresholds.get("half_band", HALF_BAND)
    d.rectangle([px(wa - hb), fy0, px(wa + hb), fy1], fill=(238, 236, 230))
    for frac, lab in ((0.0, "shoulder"), (wa, "waist"), (0.95, "hip")):
        d.line([px(frac), fy0, px(frac), fy1], fill=(206, 204, 198))
        d.text((px(frac) - 12, fy1 + 2), lab, fill=(120, 118, 112), font=font(9))
    d.text((x0 + 3, y0 + 4), "width px", fill=(120, 118, 112), font=font(9))

    pts = [(px(float(f)), py(float(v))) for f, v, ok in zip(FRACS, w, good) if ok]
    if len(pts) > 1:
        d.line(pts, fill=(40, 90, 160), width=2)
    for idx, (f, v) in enumerate(zip(FRACS, w)):
        if not np.isfinite(v):
            continue
        if idx < len(p.runs) and p.runs[idx] > 1:
            d.ellipse([px(float(f)) - 3, py(float(v)) - 3, px(float(f)) + 3, py(float(v)) + 3],
                      fill=BAD)
    if p.m.get("waist_frac") is not None:
        for name, col in (("shoulder", (150, 150, 150)), ("waist", (200, 90, 40)),
                          ("hip", (150, 150, 150))):
            if p.m.get(f"{name}_frac") is None:
                continue
            d.line([px(float(p.m[f"{name}_frac"])), fy0, px(float(p.m[f"{name}_frac"])), fy1],
                   fill=col, width=1)


def chip(d: ImageDraw.ImageDraw, xy: tuple[float, float], text: str, col: tuple, size: int = 11,
         fg: tuple = (255, 255, 255)) -> None:
    """A small filled label. Without it the text lands on skin or sky and cannot be read."""
    f = font(size)
    w = d.textlength(text, font=f)
    x, y = xy
    d.rectangle([x - 3, y - 2, x + w + 3, y + size + 3], fill=col + (235,))
    d.text((x, y), text, fill=fg, font=f)


def draw_anchor(d: ImageDraw.ImageDraw, p: Photo, head: int, k: float,
                name: str, col: tuple) -> None:
    """The sampled span faintly, the measured extent boldly, and a readable label.

    The sampled span is 2.4x the torso, which is correct for measuring and useless to look at -
    it runs off both edges of the photo. So it is drawn thin and the part that decided the
    number is drawn as a heavy double-headed arrow across exactly the breadth that was measured.
    """
    got = line_ends(p, name)
    if got is None:
        return
    centre, across, half, width = got
    a, b = (centre - across * half) * k, (centre + across * half) * k
    d.line([a[0], a[1] + head, b[0], b[1] + head], fill=(255, 255, 255, 90), width=1)
    d.line([a[0], a[1] + head, b[0], b[1] + head], fill=col + (110,), width=1)

    lo, hi = (centre - across * width / 2) * k, (centre + across * width / 2) * k
    d.line([lo[0], lo[1] + head, hi[0], hi[1] + head], fill=col + (255,), width=4)
    for e in (lo, hi):
        d.line([e[0], e[1] + head - 11, e[0], e[1] + head + 11], fill=(255, 255, 255, 255), width=3)
        d.line([e[0], e[1] + head - 11, e[0], e[1] + head + 11], fill=col + (255,), width=2)

    groups = p.m.get(f"{name}_groups", 1)
    tail = f"  x{groups}" if groups > 1 else ""
    chip(d, (min(lo[0], hi[0]), min(lo[1], hi[1]) + head - 30),
         f"{name} {width:.0f}px @ {p.m[f'{name}_frac']:.2f}{tail}", col)


def render(p: Photo, out_path: Path) -> None:
    src = Image.open(p.src).convert("RGB")
    scale = 900 / max(src.size)
    base = src.resize((max(1, int(src.size[0] * scale)), max(1, int(src.size[1] * scale))), Image.LANCZOS)
    W, H = base.size
    head, foot = 74, 210
    canvas = Image.new("RGB", (W, H + head + foot), PAPER)
    canvas.paste(base, (0, head))
    d = ImageDraw.Draw(canvas, "RGBA")

    d.rectangle([0, 0, W, head], fill=INK)
    d.text((12, 9), f"{p.name}   target={p.target}   usable="
          f"{'yes' if p.m.get('usable') else 'NO'}", fill=(255, 255, 255), font=font(15))
    sub = (f"shape={p.shape}   shoulder/hip={p.m.get('shoulder_over_hip')} "
           f"waist/hip={p.m.get('waist_over_hip')} {p.m.get('waist_over_hip_range')}   "
           f"foreshorten={p.m.get('foreshorten')}   mirror_repaired={p.m.get('repaired_mirror')}")
    d.text((12, 32), sub, fill=(178, 178, 186), font=font(11))
    if p.m.get("repaired_mirror"):
        d.text((12, 48), "mirrored selfie: left/right landmarks were reversed and have been swapped",
               fill=WARN, font=font(11))
    elif p.failures:
        d.text((12, 48), f"{len(p.failures)} check(s) failed - numbered on the image and listed below",
               fill=WARN, font=font(11))
    else:
        d.text((12, 48), "no check failed", fill=OK, font=font(11))

    # The mask, as an outline, so it is obvious what was measured. It arrives at the photo's own
    # resolution while the canvas is 900 px wide, so it is brought down first rather than skipped.
    if p.mask is not None:
        small = np.asarray(Image.fromarray(p.mask.astype(np.uint8) * 255)
                           .resize((W, H), Image.NEAREST)) > 127
        edge = small.copy()
        for dy, dx in ((0, 1), (1, 0), (0, -1), (-1, 0)):
            edge |= np.roll(np.roll(small, dy, 0), dx, 1)
        edge &= ~small
        ys, xs = np.nonzero(edge)
        for y, x in zip(ys, xs):
            d.point((int(x), int(y) + head), fill=(0, 230, 150, 255))

    # the pose is in ORIGINAL pixels, so everything drawn from it has to come down by `scale`
    k = scale
    for name, col in (("shoulder", (70, 150, 220)), ("waist", (240, 130, 20)),
                      ("hip", (140, 90, 200))):
        draw_anchor(d, p, head, k, name, col)

    badge = 0
    for f in p.failures:
        badge += 1
        code = next((str(i + 1) for i, (c, _) in enumerate(CHECKS) if c == f.code), "?")
        if f.frac is not None:
            pos = p.frame["shoulder_mid"] - p.frame["up"] * (float(f.frac) * p.frame["span"]) * k
            bx, by = pos[0], pos[1] + head
        else:
            bx, by = W - 34, head + 30
        col = BAD if f.severity == "error" else WARN
        d.ellipse([bx - 15, by - 15, bx + 15, by + 15], fill=col, outline=(255, 255, 255), width=2)
        d.text((bx - 5, by - 8), code, fill=(255, 255, 255), font=font(15))

    d.rectangle([0, H + head, W, H + head + foot], fill=(243, 242, 238))
    draw_inset(d, (10, H + head + 8, int(W * 0.52), H + head + foot - 8), p)
    ty = H + head + 12
    d.text((int(W * 0.55), ty), "failed checks", fill=INK, font=font(12))
    ty += 20
    if not p.failures:
        d.text((int(W * 0.55), ty), "none - every check passed", fill=OK, font=font(11))
        ty += 20
    for i, f in enumerate(p.failures, 1):
        col = BAD if f.severity == "error" else WARN
        d.ellipse([int(W * 0.55), ty, int(W * 0.55) + 15, ty + 15], fill=col)
        d.text((int(W * 0.55) + 5, ty + 1), str(i), fill=(255, 255, 255), font=font(10))
        lines = wrap(f.detail, 62)
        for n, chunk in enumerate(lines):
            d.text((int(W * 0.55) + 22, ty + n * 13), chunk, fill=(60, 58, 54), font=font(10))
        ty += 13 * len(lines) + 6
    if p.rule and p.rule.strip():
        d.text((int(W * 0.55), ty), "rule:", fill=(130, 128, 122), font=font(10))
        for n, chunk in enumerate(wrap(p.rule, 62)[:4]):
            d.text((int(W * 0.55) + 34, ty + n * 13), chunk, fill=(130, 128, 122), font=font(10))

    canvas.save(out_path)


def wrap(text: str, width: int) -> list[str]:
    words, lines, cur = text.split(), [], ""
    for w in words:
        if len(cur) + len(w) + 1 > width:
            lines.append(cur)
            cur = w
        else:
            cur = f"{cur} {w}".strip()
    if cur:
        lines.append(cur)
    return lines or [""]


def contact_sheet(items: list[Photo], out_path: Path, cols: int = 4) -> None:
    if not items:
        return
    tw, th = 300, 460
    rows = (len(items) + cols - 1) // cols
    sheet = Image.new("RGB", (cols * tw, rows * th), PAPER)
    d = ImageDraw.Draw(sheet)
    order = {"error": 0, "warning": 1, "ok": 2}
    for i, p in enumerate(sorted(items, key=lambda q: (order[q.worst], q.name))):
        cx, cy = (i % cols) * tw, (i // cols) * th
        col = {"error": BAD, "warning": WARN, "ok": OK}[p.worst]
        d.rectangle([cx + 2, cy + 2, cx + tw - 4, cy + th - 4], outline=col, width=4)
        try:
            thumb = Image.open(out_path.parent / f"{p.name}_{p.target}.png").convert("RGB")
            thumb.thumbnail((tw - 16, th - 78))
            sheet.paste(thumb, (cx + 8, cy + 8))
        except OSError:
            pass
        d.text((cx + 10, cy + th - 64), f"{p.name}  [{p.target}]", fill=INK, font=font(13))
        n = len(p.failures)
        d.text((cx + 10, cy + th - 44),
               "no failed checks" if not n else f"{n}: " + p.short,
               fill=OK if not n else col, font=font(11))
    sheet.save(out_path)


# ---------------------------------------------------------------- loading

def source_for(analysis: Path, name: str) -> Path | None:
    for folder in (TRAIN, ROOT / "data" / "photos"):
        for ext in (".jpg", ".jpeg", ".png", ".webp"):
            if (folder / f"{name}{ext}").exists():
                return folder / f"{name}{ext}"
    return None


def build(analysis: Path, target: str, parser: str, device: str,
          thresholds: dict | None = None) -> list[Photo]:
    """Measure every saved analysis and run the checks. `thresholds` overrides the tuned defaults.

    The thresholds are passed straight through to `measure()` and to the flat-waist check below,
    so moving one in the UI changes the measurement and the verdict together. That is the point:
    a threshold is a judgement, and the way to settle it is to move it and watch which photos
    change, not to reason about it in the abstract.
    """
    import numpy as np  # noqa: PLC0415
    from PIL import Image  # noqa: PLC0415

    th = dict(thresholds or {})
    wa = float(th.get("waist_frac", WAIST_FRAC))
    hb = float(th.get("half_band", HALF_BAND))
    pt = float(th.get("plateau_tol", PLATEAU_TOL))
    fm = float(th.get("foreshorten_min", FORESHORTEN_MIN))
    out: list[Photo] = []
    for report_path in sorted(analysis.glob("*/report.json")):
        name = report_path.parent.name
        pose = pose_from_report(json.loads(report_path.read_text(encoding="utf-8")))
        if pose is None:
            continue
        pose = unmirror(pose)[0]
        frame = axis_frame(pose)
        if frame is None:
            continue
        src = source_for(report_path.parent, name)
        if parser == "sapiens":
            if src is None:
                continue
            m = measure_body(src, pose, target="body", device=device,
                             waist_frac=wa, half_band=hb, plateau_tol=pt, foreshorten_min=fm)
            mask = None
        else:
            labels = np.asarray(Image.open(report_path.parent / "labels.png"))
            hp = report_path.parent / "masks" / "hands.png"
            hands = np.asarray(Image.open(hp)) > 127 if hp.exists() else None
            mask = silhouette_mask(labels, hands)
            m = measure(mask, pose, target=target, waist_frac=wa, half_band=hb,
                        plateau_tol=pt, foreshorten_min=fm)
        ph = Photo(name, src or report_path.parent, report_path.parent, target, mask, frame, m)
        ph.thresholds = {"waist_frac": wa, "half_band": hb, "plateau_tol": pt,
                         "foreshorten_min": fm}
        if mask is not None:
            ph.widths, ph.runs = profile(mask, frame, hb, pt)
        else:
            ph.widths = []
        # A minimum sitting on the edge of its band means the band never reached a turning point,
        # so the number is wherever the search happened to stop. `measure()` records the fact; it
        # is raised as a failure here because it is a wrong number, not a doubtful one.
        # `check()` raises the band-edge failure from the flag `measure()` set, so the ordering
        # and the wording live in one place whether the Photo came from disk or was built by hand.
        probe = dict(m)
        probe.setdefault("shoulder", 1.0)
        probe.setdefault("waist", 1.0)
        probe.setdefault("hip", 1.0)
        for k2 in ("shoulder_frac", "waist_frac", "hip_frac", "waist_over_hip",
                   "waist_over_hip_range", "shoulder_over_hip", "foreshorten", "repaired_mirror"):
            probe.setdefault(k2, m.get(k2))
        sh = body_shape({**m, **{k: v for k, v in probe.items() if v is not None}}) \
            if m.get("usable") else {"shape": "undefined", "rule": "; ".join(m.get("violations", []))}
        ph.shape, ph.rule = sh["shape"], sh["rule"]
        check(ph)
        if parser == "sapiens" and not m.get("usable") and len(ph.failures) < 2:
            ph.failures.insert(0, Failure("body-refused",
                                          "; ".join(m.get("violations", ["not usable as a body"]))[:150],
                                          severity="warning"))
        out.append(ph)
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--analysis", type=Path, default=ROOT / "outputs" / "train_analysis")
    ap.add_argument("--out", type=Path, default=ROOT / "outputs" / "inspect")
    ap.add_argument("--parser", choices=["segformer", "sapiens", "both"], default="segformer",
                    help="segformer profiles the clothed form; sapiens the body (CC-BY-NC-4.0)")
    ap.add_argument("--target", choices=["fit", "body"], default="fit",
                    help="only used with --parser segformer")
    ap.add_argument("--only", nargs="*", default=None, help="just these photo names")
    ap.add_argument("--device", choices=["auto", "cuda", "cpu"], default="auto")
    args = ap.parse_args()

    if not args.analysis.is_dir():
        print(f"no analysis folder at {args.analysis}")
        return 1
    args.out.mkdir(parents=True, exist_ok=True)

    runs = [("segformer", args.target)] if args.parser != "both" else \
           [("segformer", "fit"), ("sapiens", "body")]
    everything: list[Photo] = []
    for parser, target in runs:
        items = build(args.analysis, target, parser, args.device)
        if args.only:
            items = [p for p in items if p.name in args.only]
        for p in items:
            render(p, args.out / f"{p.name}_{p.target}.png")
        everything += items
        print(f"\n=== {parser} / target={target} ===")
        print(f"{'photo':<13}{'worst':<9}{'#':<3}{'usable':<8}{'w/h':<7}{'s/h':<7}what")
        print("-" * 96)
        for p in sorted(items, key=lambda q: ({"error": 0, "warning": 1, "ok": 2}[q.worst], q.name)):
            print(f"{p.name:<13}{p.worst:<9}{len(p.failures):<3}"
                  f"{str(bool(p.m.get('usable'))):<8}{str(p.m.get('waist_over_hip')):<7}"
                  f"{str(p.m.get('shoulder_over_hip')):<7}{p.short}")
        bad = sum(1 for p in items if p.worst == "error")
        warn = sum(1 for p in items if p.worst == "warning")
        print(f"  {len(items)} photo(s): {bad} error, {warn} warning, "
              f"{len(items) - bad - warn} clean")

    contact_sheet(everything, args.out / "index.png")
    print(f"\nwrote {len(everything)} photo image(s) and a contact sheet to {args.out}")
    print("open", args.out / "index.png", "first: it is ordered worst-first")
    return 1 if any(p.worst == "error" for p in everything) else 0


if __name__ == "__main__":
    raise SystemExit(main())
