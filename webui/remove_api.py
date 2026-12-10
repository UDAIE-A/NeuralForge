"""Object removal for the Image Studio: remove a bag, and look at the mask before you spend a run.

Mounted by webui/server.py under /remove; the UI is the Remove block in webui/static/image.html
and the mask editor it opens. The removal itself is scripts/remove_object.py, run as a job the
same way change-clothes jobs are (webui/image_api._launch, non-worker: remove_object.py loads its
own models and the resident worker hardcodes change_clothes.main, so a worker job would be handed
the wrong script). The object table, the fill prompts and the negative prompt are imported from
that script rather than copied here, because a second list of "what can be removed" is a second
list to forget.

The reason this router exists at all is the mask. SegFormer's clothes label map is trained on
fashion photography; asked for `bag` on a canvas tote it returned 1,451 px - 0.33% of the frame,
mostly the strap, missing the body - because a handbag and a canvas tote are not the same shape.
That mask is a starting point, not an answer, and a wrong mask is worse than no mask: the job
succeeds, the result is plausible, and the wrong part of the person got repainted. So:

  * the browser paints the mask, because the server has no way to ask "is this the whole bag?";
  * every server-side number (area, bounding box, connected components) exists so a partial mask
    is visible rather than guessed at - a strap plus a body is two components, and that count is
    the thing that makes an incomplete mask obvious;
  * nothing that loads a diffusion model runs until the exact bytes of the mask have been
    rendered back over the photo and the browser has sent back the hash of that render
    (`preview_hash`). Repaint the mask after the dry run and the hash no longer matches, so the
    run is refused. That is the whole "preview before you spend" mechanism, and it is enforced
    server-side rather than trusted to a disabled button;
  * a mask over 35% of the frame needs `confirm` as well, because that much removal has to invent
    most of the picture (remove_object.py prints the same warning at the same number).

Stage reporting is this router's other job. remove_object.py prints nothing between choosing the
generation device and the first diffusion step: FLUX reads ~15 GB of weights and moves 7 GB of
them across PCIe first. The page sat at "Mask ready" through a whole successful run for exactly
that reason, so `Stage` watches the job's log and writes `stage:` lines into it when the stage
changes, plus a heartbeat when a stage goes quiet. A quiet stage must never read as a hang.
"""

from __future__ import annotations

import base64
import binascii
import hashlib
import io
import os
import re
import subprocess
import sys
import threading
import time
import uuid
from pathlib import Path

import numpy as np
from PIL import Image

from fastapi import APIRouter, HTTPException
from fastapi.responses import JSONResponse
from pydantic import BaseModel

ROOT = Path(__file__).resolve().parent.parent
SCRIPTS = ROOT / "scripts"
if str(SCRIPTS) not in sys.path:      # remove_object.py imports its own siblings by name
    sys.path.insert(0, str(SCRIPTS))

import remove_object  # noqa: E402  (OBJECTS, FILL - the engine's tables, not a copy of them)

router = APIRouter(prefix="/remove")

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
OUT = ROOT / "outputs"                 # mounted by server.py at /outputs
REMOVED = OUT / "removed"              # where remove_object.py writes
BASE = REMOVED / "ui"                  # everything this router writes lives under here
MASK_MAX_SIDE = 1024                   # == remove_object.py's --res, on purpose; see editor_size()
WARN_FRACTION = 0.35                   # remove_object.py warns at this number too
CHANGED_LEVEL = 8                      # mean per-channel difference that counts as "changed"
MAX_MASK_BYTES = 12 * 1024 * 1024
SUBPROCESS_TIMEOUT = 900               # segmentation and SAM both fit in this or have hung

# The six objects the picker leads with, then whatever else remove_object.py knows. The order is
# here rather than in the page because OBJECTS is the engine's list and OBJECTS is not ordered.
LEAD = ("bag", "sunglasses", "hat", "scarf", "belt", "logo")
# Where OBJECTS maps a name onto a label that means something else. remove_object.py says so in
# comments; this says it to the user, because a seed that lands somewhere else is a wrong mask.
SEED_NOTE = {
    "watch": "the parser has no wrist class - this seeds on 'bag', so expect to paint it yourself",
    "logo": "there is no logo class - this seeds on 'bag', so paint the logo yourself",
}


# ----------------------------------------------------------------------------- paths

def _safe_name(raw: str) -> str:
    """The stem, sanitised. NOT truncated: mask_brush.py and remove_object.py both name their
    files after `Path(image).stem`, so a truncated stem here would look for a file that does not
    exist. Only the characters are changed."""
    return re.sub(r"[^A-Za-z0-9_-]+", "_", Path(raw or "").stem).strip("_") or "image"


def _find_mask(session: Path, stem: str) -> Path:
    """The mask a mask script wrote into this session folder.

    Globbed rather than computed from the stem: the two scripts name their output after the photo
    with their own rules, and a lookup that assumed this router's idea of the stem would look for
    a file that does not exist.
    """
    direct = session / f"{stem}_mask.png"
    if direct.is_file():
        return direct
    found = sorted(session.glob("*_mask.png"), key=lambda p: p.stat().st_mtime, reverse=True)
    return found[0] if found else direct


def _token(raw: str) -> str:
    """The browser's session id. Sanitised rather than trusted: it becomes a folder name."""
    t = re.sub(r"[^a-z0-9]+", "", (raw or "").lower())[:24]
    return t or uuid.uuid4().hex[:24]


def _session(raw: str) -> Path:
    d = BASE / _token(raw)
    d.mkdir(parents=True, exist_ok=True)
    return d


def _photo(rel: str) -> Path:
    """The photo to work on, from a path the browser sends. Resolved before anything is opened."""
    p = (ROOT / (rel or "").strip().lstrip("/")).resolve()
    if not p.is_relative_to(ROOT.resolve()) or p.suffix.lower() not in IMAGE_EXTS or not p.is_file():
        raise HTTPException(400, "that photo is not on this machine - upload it again")
    return p


def _produced(raw: str) -> Path:
    """A file this workflow produced. Accepts a repo-relative path or the /outputs URL of one,
    and refuses anything outside outputs/removed - the mask and the result both come back from the
    browser, so neither may name an arbitrary file."""
    rel = (raw or "").strip()
    if rel.startswith("/outputs/"):
        rel = "outputs/" + rel[len("/outputs/"):]
    p = (ROOT / rel).resolve()
    if (not p.is_relative_to(REMOVED.resolve()) or p.suffix.lower() not in IMAGE_EXTS
            or not p.is_file()):
        raise HTTPException(400, "that is not a file from a removal run")
    return p


def _url(p: Path) -> str:
    """Browser URL for a file under outputs/ (mounted at /outputs by server.py)."""
    try:
        return "/outputs/" + p.resolve().relative_to(OUT.resolve()).as_posix()
    except ValueError:
        return ""


def _rel(p: Path) -> str:
    return p.resolve().relative_to(ROOT).as_posix()


# ----------------------------------------------------------------------------- the mask

def _mask_bytes(body: str) -> bytes:
    """The painted mask as PNG bytes: a data URL from canvas.toDataURL(), or bare base64."""
    raw = (body or "").strip()
    if raw.startswith("data:"):
        raw = raw.split(",", 1)[-1]
    try:
        data = base64.b64decode(raw, validate=True)
    except (binascii.Error, ValueError):
        raise HTTPException(400, "the mask did not arrive as valid base64")
    if not data.startswith(b"\x89PNG\r\n\x1a\n"):
        raise HTTPException(400, "the mask must be a PNG")
    if len(data) > MAX_MASK_BYTES:
        raise HTTPException(400, f"that mask is {len(data) // (1024 * 1024)} MB; paint a smaller one")
    return data


def _mask_image(data: bytes) -> Image.Image:
    try:
        im = Image.open(io.BytesIO(data))
        im.load()
    except Exception as e:
        raise HTTPException(400, f"the mask is not a readable image ({e})")
    if im.width * im.height > 40_000_000:
        raise HTTPException(400, "that mask is larger than any photo this studio works on")
    # The editor paints white onto a transparent canvas, so "painted" lives in the alpha channel
    # and the RGB underneath a painted pixel is white whether or not it is still painted. Erasing
    # is globalCompositeOperation='destination-out', which zeroes alpha and LEAVES the white RGB
    # behind - so im.convert("L") reads an erased pixel as solid white and every right-click erase
    # is silently undone. Measured on a 40x40 canvas: 200 pixels erased, 200 read back as mask.
    # Compositing over black is what uses the alpha, and it is also correct for an opaque black
    # and white mask, where the composite changes nothing.
    if im.mode in ("RGBA", "LA") or "transparency" in im.info:
        im = Image.alpha_composite(Image.new("RGBA", im.size, (0, 0, 0, 255)), im.convert("RGBA"))
    return im.convert("L")          # white = repaint, which is remove_object.py's convention


def _components(on: np.ndarray) -> tuple[int, float]:
    """(how many separate pieces, the biggest one's share of the total).

    This is the number that catches an incomplete mask. A canvas tote is a strap and a body: the
    detector finds one, so a count of 1 on a bag is the mask missing half of it.
    """
    import cv2

    n, _, stats, _ = cv2.connectedComponentsWithStats(on.astype(np.uint8), 8)
    if n <= 1:
        return 0, 0.0
    areas = stats[1:, cv2.CC_STAT_AREA]
    return int(n - 1), round(float(areas.max()) / max(1, float(areas.sum())), 3)


def _stats(mask: Image.Image) -> dict:
    """What the mask covers, in the numbers a person can act on: a share of the frame, where it
    is, and how many separate things it is."""
    on = np.asarray(mask) > 127
    w, h = mask.size
    px = int(on.sum())
    d: dict = {"width": w, "height": h, "pixels": px,
               "fraction": round(px / max(1, on.size), 5), "area_pct": round(100 * px / max(1, on.size), 2)}
    if px:
        ys, xs = np.nonzero(on)
        x0, y0, x1, y1 = int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())
        d["bbox"] = [x0, y0, x1, y1]
        d["bbox_pct"] = [round(100 * x0 / w, 1), round(100 * y0 / h, 1),
                         round(100 * (x1 - x0) / w, 1), round(100 * (y1 - y0) / h, 1)]
        n, biggest = _components(on)
        d["components"], d["largest_component"] = n, biggest
    else:
        d.update(bbox=None, bbox_pct=None, components=0, largest_component=0.0)
    d["warn"] = d["fraction"] > WARN_FRACTION
    return d


def editor_size(w: int, h: int, max_side: int = MASK_MAX_SIDE) -> tuple[int, int]:
    """The working resolution of a photo, as remove_object.py's fit_image() computes it.

    The browser paints its mask on a canvas of exactly this size, so the mask that gets uploaded
    is the mask the engine works on - no resampling step for a wrong-looking mask to come from.
    Mirrored in the page (fitCanvasSize); /remove/seed returns the authoritative value and the
    page prefers it.
    """
    scale = min(1.0, max_side / max(w, h))
    return int(w * scale) // 8 * 8, int(h * scale) // 8 * 8


def _tinted(photo: Path, mask: Image.Image) -> Image.Image:
    """The dry run: the photo with the mask over it in red, at the MASK's resolution.

    mask_brush.py draws this at the photo's full size; here the mask is the canvas the user just
    painted, and this render is at its own resolution so the picture is the thing the engine gets
    rather than an upscale of it. The red is the same red as the preview the CLI writes.
    """
    side = Image.open(photo).convert("RGB").resize(mask.size, Image.LANCZOS)
    side.paste((255, 40, 40), (0, 0), mask)
    return side


def _write_mask(dest: Path, mask: Image.Image) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    mask.save(dest)
    return dest


def _to_working(mask: Image.Image, pw: int, ph: int) -> Image.Image:
    """Put a mask at the engine's working resolution, which is also the editor canvas's size.

    A mask generated at the photo's full size has to come down by some factor before
    remove_object.py can use it, and it does that with NEAREST - which samples, so a strap 14 px
    wide at 1440 comes back 7 px wide at 768 with rows simply skipped. Averaging first and then
    thresholding keeps the covered area instead of sampling it: a box filter makes a 50%-covered
    pixel sit at 127, right on the cut, and the strap survives as a continuous 7 px band.

    Doing it here rather than in the engine also fixes the click arithmetic. The page sizes its
    canvas from work_size, and /remove/sam scales a click by photo_size / work_size. If work_size
    were the full photo, the page would grow the canvas to 1440x1920 while the server kept
    multiplying by 1440/768, so the second click on the canvas landed 1.875x off. One size, used by
    the canvas, the click conversion and the engine, is the only arrangement where those three
    agree.
    """
    w, h = editor_size(pw, ph)
    if mask.size == (w, h):
        return mask
    small = mask.resize((w, h), Image.BOX)
    return small.point(lambda v: 255 if v >= 127 else 0, "L")


def _mask_response(photo: Path, mask: Image.Image, session: Path, stem: str) -> dict:
    """One shape for every endpoint that hands a mask back, so the page has one code path."""
    with Image.open(photo) as im:
        pw, ph = im.size
    mask = _to_working(mask, pw, ph)
    m = _write_mask(session / f"{stem}_mask.png", mask)
    preview = _tinted(photo, mask)
    pv = _write_mask(session / f"{stem}_mask_preview.png", preview.convert("RGB"))
    return {"ok": True, "mask": _url(m), "preview": _url(pv), "preview_path": _rel(pv),
            "stats": _stats(mask), "work_size": list(mask.size)}


# ----------------------------------------------------------------------------- SAM

_SAM = SCRIPTS / "sam_mask.py"
_sam_help: tuple | None = None          # ((mtime, size), info) - re-probed when the file changes
_sam_lock = threading.Lock()


def _sam_probe() -> dict:
    """What scripts/sam_mask.py can be called with, read from its own --help.

    The script is being written alongside this one and its flags are not fixed yet, so nothing
    here hardcodes a spelling: the option strings it advertises decide the argv. If the file is
    absent the answer is `available: False` and the page says so in the editor rather than
    quietly falling back to a seed the user thinks was automatic.
    """
    # Cached, and re-probed when the file changes: the probe costs a process launch, and the
    # script it probes is being written right now.
    global _sam_help
    with _sam_lock:
        stamp = (_SAM.stat().st_mtime_ns, _SAM.stat().st_size) if _SAM.is_file() else None
        if _sam_help is not None and _sam_help[0] == stamp:
            return _sam_help[1]
        info: dict = {"available": False, "why": ""}
        if not _SAM.is_file():
            info["why"] = (f"{_SAM.name} is not here, so there is nothing to click-mask with. "
                           "Paint the mask by hand, or start from the parser seed and Expand it.")
        else:
            try:
                out = subprocess.run([sys.executable, str(_SAM), "--help"], cwd=str(ROOT),
                                     capture_output=True, text=True, timeout=180,
                                     encoding="utf-8", errors="replace")
            except Exception as e:
                info["why"] = f"{_SAM.name} would not run --help ({e}). Paint the mask by hand."
            else:
                help_text = (out.stdout or "") + (out.stderr or "")
                opts = sorted(set(re.findall(r"--[a-z0-9][a-z0-9-]*", help_text)))
                # A script that cannot print its own usage is a script this router cannot drive.
                # argparse exits 0 for --help, so a traceback here means it is broken - and calling
                # it "available" would put an Auto button in the editor that cannot work.
                if out.returncode != 0 or not opts:
                    tail = next((l for l in reversed((out.stderr or "").splitlines()) if l.strip()),
                                "no --help")
                    info["why"] = (f"{_SAM.name} did not print a usage line, so there is nothing to "
                                   f"click-mask with: {tail.strip()[:160]}. Paint the mask by hand, "
                                   f"or start from the parser seed and Expand it.")
                else:
                    info.update(available=True,
                                model=(ROOT / "checkpoints" / "sam2.1-large" / "config.json").exists(),
                                help=help_text, options=opts,
                                point_flags=[f for f in opts if re.search(
                                    r"point|click|prompt|coord|label|\bxy\b", f)])
        _sam_help = (stamp, info)
        return info


def _first(opts: set[str], names: tuple[str, ...]) -> str | None:
    for n in names:
        if n in opts:
            return n
    return None


def _out_is_dir(help_text: str, option: str) -> bool:
    """Whether an --out flag wants a folder or the mask file itself.

    Both spellings are in use in this repo and they are not interchangeable: mask_brush.py takes a
    directory and writes `<stem>_mask.png` into it, sam_mask.py takes the mask path and writes
    `<stem>_mask.png` beside it. Passing a directory where a file is wanted produces
    `outputs/removed/ui/session_mask.png` next to the session folder, and the mask silently does
    not arrive - so it is read out of the help text rather than guessed.
    """
    for line in help_text.splitlines():
        # the flag has to start the line: `--out` must not match the `--out-dir` line
        m = re.match(rf"\s*{re.escape(option)}(?![\w-])", line)
        if not m:
            continue
        if re.search(r"\b(director|folder)", line, re.I) or re.match(r"\s*DIR\b", line[m.end():]):
            return True
    return False


def _sam_argv(image: Path, mask_path: Path, point: tuple[int, int], probe: dict) -> list[str]:
    """argv for sam_mask.py with one prompt point, built from the flags it advertises.

    Nothing here assumes a spelling. The script is being written alongside this router and its
    flags are not frozen, so `--help` decides: an `--image` if it wants one, else a positional; a
    point as either two numbers or one comma-joined pair, chosen by the metavar argparse printed
    (passing "x,y" to a nargs=2 flag is the kind of thing that silently masks nothing); and the
    output where it says so. If it wants something this cannot express, it says that out loud
    rather than guessing twice.
    """
    opts = set(probe.get("options") or [])
    help_text = probe.get("help") or ""
    argv = [sys.executable, str(_SAM)]
    argv += [str(image)] if not (f := _first(opts, ("--image", "--photo", "--input"))) else [f, str(image)]
    if (o := _first(opts, ("--out", "--out-dir", "--output", "--output-dir"))):
        target = mask_path.parent if _out_is_dir(help_text, o) else mask_path
        argv += [o, str(target)]
    if (d := _first(opts, ("--device",))):
        argv += [d, "cuda"]
    x, y = str(int(point[0])), str(int(point[1]))
    if (a := _first(opts, ("--point-x", "--x", "--px", "--prompt-x"))) and (
            b := _first(opts, ("--point-y", "--y", "--py", "--prompt-y"))):
        argv += [a, x, b, y]
    elif (p := _first(opts, ("--point", "--points", "--prompt", "--click", "--coords", "--xy"))):
        meta = _metavar(help_text, p)
        joined = meta == "" or "," in meta
        argv += [p, f"{x},{y}" if joined else x]
        if not joined:
            argv.append(y)
    else:
        raise HTTPException(500, f"{_SAM.name} advertises no point flag I can pass a click to "
                                 f"(it has: {', '.join(sorted(opts)) or 'none'}). Add one "
                                 f"(--point X Y or --point X,Y) and this router will use it; "
                                 f"until then, use the seed and the brush.")
    return argv


def _metavar(help_text: str, option: str) -> str:
    """The metavar argparse printed for `option`, to tell '--point X Y' from '--point X,Y'."""
    for line in help_text.splitlines():
        if option in line and line.strip().startswith("-"):
            tail = line.split(option, 1)[1].strip()
            m = re.match(r"([A-Z][A-Z0-9_,.\[\]]*)", tail)
            if m:
                return m.group(1)
    return ""


# ----------------------------------------------------------------------------- stages

class Stage:
    """Writes stage names into a running job's log, because the script's prose is too sparse.

    remove_object.py prints its mask line, then the device lines, then goes quiet while FLUX
    loads. The page's own heartbeat covers part of that; this makes the stage explicit and names
    it, so "Inpainting - still working, 48s" is on screen instead of a frozen bar.
    """

    RULES = (
        (re.compile(r"^stage: "), None),                       # our own lines: pass them through
        (re.compile(r"^mask: "), "reading the mask"),
        (re.compile(r"^mask covers"), "mask ready"),
        (re.compile(r"device for object masks"), "looking for the object label"),
        (re.compile(r"device for generation"), "loading the inpainting model"),
    )

    def __init__(self, job_id: str, polls: float = 1.5, quiet_after: float = 20.0):
        self.job_id, self.polls, self.quiet_after = job_id, polls, quiet_after
        self.name = ""
        self.real = 0          # log length, ignoring the lines this writes
        self.last = time.time()

    @staticmethod
    def stage_of(lines: list[str]) -> str:
        name = "starting"
        for line in lines:
            s = line.strip()
            if re.search(r"\d+%\|", s):
                name = "inpainting"                 # a tqdm bar only appears during the diffusion
                continue
            m = re.match(r"^\[(\d+)/(\d+)\]", s)
            if m:
                name = f"saving result {m.group(1)} of {m.group(2)}"
                continue
            for rx, label in Stage.RULES:
                if rx.search(s):
                    name = label or s.replace("stage: ", "").strip()
        return name

    def run(self) -> None:
        from webui import image_api                       # the job registry the page polls

        threading.Thread(target=self._watch, args=(image_api,), daemon=True).start()

    def _watch(self, image_api) -> None:
        job = image_api.JOBS.get(self.job_id)
        if job is None:
            return
        deadline = time.time() + 4 * 3600                 # a backstop, not a limit
        while time.time() < deadline:
            job = image_api.JOBS.get(self.job_id)
            if job is None or job.status not in ("running", "stopping"):
                return
            # the first pass runs immediately: a job that fails inside three seconds (which is what
            # happens when the engine will not load on the device asked for) would otherwise
            # finish before the first tick and get no stage names at all
            lines = list(job.log)
            real = [l for l in lines if not l.strip().startswith("stage: ")]
            if len(real) != self.real:
                self.real, self.last = len(real), time.time()
            name = self.stage_of(lines)
            if name != self.name:
                self.name = name
                job.log.append(f"stage: {name} ({round(time.time() - job.started)}s)")
            elif time.time() - self.last >= self.quiet_after:
                self.last = time.time()
                job.log.append(f"stage: {name} - nothing is printed while the model works "
                               f"({round(time.time() - job.started)}s in)")
            time.sleep(self.polls)


# ----------------------------------------------------------------------------- info

@router.get("/info")
def info():
    """What the Remove block needs to draw itself: the object list from the engine, whether SAM is
    here, which engines are downloaded, and the parser's honest limitations."""
    names = [n for n in LEAD if n in remove_object.OBJECTS]
    names += [n for n in sorted(remove_object.OBJECTS) if n not in names]
    label_names = remove_object.LABELS        # re-exported by remove_object from change_clothes
    return {
        "objects": [{"name": n, "label": remove_object.OBJECTS[n],
                     "label_name": label_names.get(remove_object.OBJECTS[n], "?"),
                     "fill": remove_object.FILL.get(n, ""), "note": SEED_NOTE.get(n, "")}
                    for n in names],
        "sam": _sam_probe(),
        "engines": {"flux": (ROOT / "checkpoints" / "flux2-klein-4b" / "model_index.json").exists(),
                    "sd15": (ROOT / "checkpoints" / "sd15-inpaint").is_dir()},
        "editor_max": MASK_MAX_SIDE,
        "warn_fraction": WARN_FRACTION,
        "caveat": ("The clothes label map was trained on fashion photography: on a canvas tote it "
                   "found the strap and missed the body. Treat every seed as a starting point."),
    }


# ----------------------------------------------------------------------------- seeds

class SeedRequest(BaseModel):
    image: str
    object: str = "bag"
    grow: int = 8
    token: str = ""


def _run_script(cmd: list[str], cwd: Path) -> tuple[int, list[str]]:
    """Run one of the mask scripts and keep its prose. It is the message to the user: it says how
    much of the object was found and whether most of what it found is a few pixels wide."""
    p = subprocess.run(cmd, cwd=str(cwd), capture_output=True, text=True, timeout=SUBPROCESS_TIMEOUT,
                       encoding="utf-8", errors="replace",
                       env={**os.environ, "PYTHONIOENCODING": "utf-8", "PYTHONUNBUFFERED": "1"})
    lines = [l.rstrip() for l in (p.stdout or "").splitlines() if l.strip()]
    lines += [l.rstrip() for l in (p.stderr or "").splitlines() if l.strip()]
    return p.returncode, lines


@router.post("/seed")
def seed(req: SeedRequest):
    """The parser's mask for this object, written out so it can be painted. Blocking on purpose:
    SegFormer on the CPU is a few seconds and nothing heavier, and the page shows a spinner for it.
    """
    photo = _photo(req.image)
    if req.object not in remove_object.OBJECTS:
        raise HTTPException(400, f"remove_object.py does not know {req.object!r}")
    session = _session(req.token)
    stem = _safe_name(photo.name)
    for old in session.glob("*_mask*.png"):
        old.unlink()                    # a failed re-detect must not read the previous seed
    rc, lines = _run_script(
        [sys.executable, str(SCRIPTS / "mask_brush.py"), str(photo), req.object,
         "--grow", str(max(0, min(40, req.grow))), "--out", str(session)], ROOT)
    mask_path = _find_mask(session, stem)
    if rc != 0 or not mask_path.is_file():
        raise HTTPException(400, _why_failed(lines) or "the detector found nothing here")
    out = _mask_response(photo, Image.open(mask_path).convert("L"), session, stem)
    out["source"] = "parser"
    out["log"] = lines
    out["note"] = _seed_note(lines, req.object, out["stats"])
    return out


def _why_failed(lines: list[str]) -> str:
    """The line from a mask script worth showing a user.

    mask_brush.py ends with two lines of advice about painting, so "the last line" on a failed run
    is usually advice rather than a reason. The first line that looks like a complaint wins.
    """
    for l in lines:
        if re.search(r"error|traceback|no such|not found|cannot|can't|failed|exception", l, re.I):
            return l.strip()
    for l in lines:
        if l.startswith(("Usage:", "usage:")):
            return l.strip()
    return (lines or [""])[-1].strip() if lines else ""


def _seed_note(lines: list[str], obj: str, stats: dict) -> str:
    """One line saying what the seed is worth, in the case that matters: mostly-strap.

    mask_brush.py prints "mostly strap" itself, but only when thin_rows is over half of the rows it
    found. A seed can be a fragment without crossing that line - measured here, 42 of 86 rows - and
    the number that catches it is the ratio, so it is read out of the script's own line rather than
    waiting for a word.
    """
    if not stats.get("pixels"):
        return ("the parser found nothing here. Paint the object yourself." +
                (" " + SEED_NOTE[obj] if obj in SEED_NOTE else ""))
    rows, thin = _rows_thin(lines)
    parts = stats.get("components", 0)
    bits = [f"{stats['area_pct']:.2f}% of the frame in {parts} part{'s' if parts != 1 else ''}"]
    if rows and thin / rows >= 0.3:
        bits.append(f"{thin} of its {rows} rows are under 12 px wide, so most of what was found is "
                    f"a strap and the body is missing - paint that in")
    if obj in SEED_NOTE:
        bits.append(SEED_NOTE[obj])
    return "; ".join(bits) + "."


def _rows_thin(lines: list[str]) -> tuple[int, int]:
    """(rows, thin_rows) out of mask_brush.py's "seed mask: N px of X over R rows, T under 12 px
    wide" line. Zero when the line is absent rather than a guess."""
    m = re.search(r"over (\d+) rows,\s*(\d+) under 12", " ".join(lines))
    return (int(m.group(1)), int(m.group(2))) if m else (0, 0)


class SamRequest(BaseModel):
    image: str
    object: str = "bag"
    x: float = 0.0
    y: float = 0.0
    token: str = ""


@router.post("/sam")
def sam(req: SamRequest):
    """A mask from one click, by SAM 2.1, if scripts/sam_mask.py is here to do it.

    The point arrives in the working resolution of the photo (the resolution the editor's canvas is)
    and is scaled to original-photo pixels here, because that is what a point prompt means to SAM.
    If the script is absent this is a 409 with the reason, so the page can say which gesture to use
    instead - never a silent fall back to a seed the user believes was automatic.
    """
    probe = _sam_probe()
    if not probe.get("available"):
        raise HTTPException(409, probe.get("why") or "no click-masking script is installed")
    photo = _photo(req.image)
    session = _session(req.token)
    stem = _safe_name(photo.name)
    # _photo hands back a Path, so the size has to come off the opened image - asking the path for
    # .width is an AttributeError, and it happened inside this route so the page only ever saw a
    # bare 500 with no body, on the one gesture the whole editor is built around.
    with Image.open(photo) as im:
        pw, ph = im.size
    w, h = editor_size(pw, ph)
    # the click arrives in working-resolution pixels (the canvas is that size) but SAM wants
    # original-photo pixels, so it is scaled here rather than in the page
    fx_, fy_ = pw / w, ph / h
    point = (max(0, min(pw - 1, int(float(req.x) * fx_))),
             max(0, min(ph - 1, int(float(req.y) * fy_))))
    mask_path = session / f"{stem}_mask.png"
    argv = _sam_argv(photo, mask_path, point, probe)
    for old in session.glob("*_mask*.png"):
        old.unlink()                     # a failed click must not read an earlier mask
    try:
        rc, lines = _run_script(argv, session)
    except subprocess.TimeoutExpired:
        raise HTTPException(504, f"{_SAM.name} did not finish in {SUBPROCESS_TIMEOUT // 60} minutes - "
                                 "it may be downloading SAM 2.1, or the click missed and it is "
                                 "searching the whole frame")
    made = sorted(p.name for p in session.glob("*.png"))
    mask_path = _find_mask(session, stem)
    if rc != 0 or not mask_path.is_file():
        if not mask_path.is_file():
            raise HTTPException(500, f"{_SAM.name} ran but wrote no mask (it wrote "
                                     f"{', '.join(made) or 'nothing'}), so it did not take the point "
                                     f"this router passes it: {' '.join(argv[1:])}")
        raise HTTPException(400, _why_failed(lines) or f"{_SAM.name} exited {rc}")
    out = _mask_response(photo, Image.open(mask_path).convert("L"), session, stem)
    out["source"] = "sam"
    out["point"] = list(point)
    out["click"] = [int(req.x), int(req.y)]
    out["argv"] = argv[1:]
    out["log"] = lines
    out["note"] = ("SAM 2.1 from your click. Check it covers the whole object - one click on a strap "
                   "gives a strap, and a bag is a strap and a body.")
    return out


class EditRequest(BaseModel):
    image: str
    mask: str
    op: str = "grow"            # grow | shrink | clear
    px: int = 8
    token: str = ""


@router.post("/edit")
def edit(req: EditRequest):
    """Grow or shrink the painted mask without a round trip of painting.

    This is the fallback gesture when there is no SAM: the parser found a strap and the real
    object is a strap plus a body, and widening what was found is one click rather than twenty.
    """
    photo = _photo(req.image)
    mask = _mask_image(_mask_bytes(req.mask))
    import cv2

    arr = (np.asarray(mask) > 127).astype(np.uint8)
    px = max(1, min(60, int(req.px)))
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * px + 1,) * 2)
    if req.op == "grow":
        arr = cv2.dilate(arr, k)
    elif req.op == "shrink":
        arr = cv2.erode(arr, k)
    elif req.op == "clear":
        arr = np.zeros_like(arr)
    else:
        raise HTTPException(400, "op must be grow, shrink or clear")
    session = _session(req.token)
    out = _mask_response(photo, Image.fromarray(arr * 255), session, _safe_name(photo.name))
    out["source"] = "edit"
    out["op"] = req.op
    return out


class PreviewRequest(BaseModel):
    image: str
    mask: str
    token: str = ""


@router.post("/preview")
def preview(req: PreviewRequest):
    """The dry run. Writes the mask and renders it over the photo at the mask's own resolution,
    and returns the numbers plus the hash of the exact bytes it rendered. `/remove/run` will only
    accept a mask whose hash is the one this returned, so a mask edited after the dry run cannot
    reach the model."""
    photo = _photo(req.image)
    data = _mask_bytes(req.mask)
    mask = _mask_image(data)
    out = _mask_response(photo, mask, _session(req.token), _safe_name(photo.name))
    out["hash"] = hashlib.sha256(data).hexdigest()
    out["note"] = ("This is exactly what will be repainted. Nothing has been run yet."
                   if not out["stats"]["warn"] else
                   f"{out['stats']['area_pct']}% of the frame is marked. Removing this much has to "
                   f"invent most of the picture; expect it to change more than the object.")
    return out


# ----------------------------------------------------------------------------- the run

class RunRequest(BaseModel):
    image: str
    object: str = "bag"
    mask: str = ""                 # base64 PNG, exactly what the editor holds
    preview_hash: str = ""         # the hash /remove/preview gave for those bytes
    confirm: bool = False
    token: str = ""
    fill: str | None = None
    seed: int | None = None
    num: int = 2
    steps: int | None = None
    guidance: float | None = None
    engine: str | None = None
    device: str = "auto"


@router.post("/run")
def run(req: RunRequest):
    """Launch remove_object.py on the mask in the editor, as a job the page polls.

    The order of the checks is the point of this endpoint: an empty mask is refused, a mask that
    was never dry-run is refused, a mask edited since its dry run is refused, and a mask over 35%
    of the frame is refused until it is confirmed. Only then is a diffusion model touched.
    """
    if req.object not in remove_object.OBJECTS:
        raise HTTPException(400, f"remove_object.py does not know {req.object!r}")
    photo = _photo(req.image)
    if not req.mask:
        raise HTTPException(400, "there is no mask to work from - open the editor first")
    data = _mask_bytes(req.mask)
    mask = _mask_image(data)
    stats = _stats(mask)
    if not stats["pixels"]:
        raise HTTPException(400, "the mask is empty - there is nothing to remove")
    if not req.preview_hash:
        raise HTTPException(400, "look at the mask first: press Dry run before removing anything")
    if hashlib.sha256(data).hexdigest() != req.preview_hash:
        raise HTTPException(400, "the mask changed since the dry run - press Dry run again so you "
                                 "see what this one does")
    if stats["warn"] and not req.confirm:
        return JSONResponse(status_code=400, content={
            "detail": f"{stats['area_pct']}% of the frame is marked for removal",
            "needs_confirm": True, "stats": stats,
            "warn": ("that much removal has to invent most of the picture - it will change more "
                     "than the object. Shrink the mask, or press Remove anyway if that is what "
                     "you meant")})

    session = _session(req.token)
    stem = _safe_name(photo.name)
    out_dir = session / "run"
    out_dir.mkdir(parents=True, exist_ok=True)
    mask_path = _write_mask(out_dir / f"{stem}_mask_edit.png", mask)   # what the job will read

    cmd = [sys.executable, str(SCRIPTS / "remove_object.py"), str(photo), req.object,
           "--mask", str(mask_path), "--out", str(out_dir),
           "--num", str(max(1, min(6, req.num))), "--device", req.device]
    if req.fill:
        cmd += ["--fill", req.fill[:300]]
    if req.engine in ("flux", "sd15"):
        cmd += ["--engine", req.engine]
    if req.seed is not None:
        cmd += ["--seed", str(int(req.seed))]
    if req.steps is not None:
        cmd += ["--steps", str(int(req.steps))]
    if req.guidance is not None:
        cmd += ["--guidance", str(float(req.guidance))]

    from webui import image_api                       # the job registry and the one-GPU rule
    if not hasattr(image_api, "_launch"):
        raise HTTPException(500, "webui/image_api.py no longer has _launch(); object removal needs "
                                 "it to share the one-job-at-a-time rule and the Stop button")
    job = image_api._launch("remove", cmd, out_dir,
                            {"image": _url(photo), "object": req.object, "num": req.num,
                             "mask": _url(mask_path), "area_pct": stats["area_pct"]}, worker=False)
    # _launch hands back job.to_dict(), not the Job, so the id is a key and not an attribute.
    # Reaching for job.id here raised AttributeError inside the route, i.e. a bare 500 with no
    # body, on the button the whole page exists for - and only after the model had been queued.
    Stage(job["id"]).run()
    # The page's job poll lists every PNG in the output folder, and that folder also holds the mask
    # this job read (`_mask_edit.png`, which is what was previewed) and the one remove_object.py
    # saves for itself (`_mask.png`, at the working resolution). The results are the ones named by
    # remove_object.py: `<stem>_no<object>_<i>_seed<n>.png`. Both patterns are said here rather than
    # re-derived from the stem in the page, where the stem is only half known.
    prefix = _url(out_dir) + "/"
    return {"ok": True, "job": job, "dir": _rel(out_dir), "mask": _rel(mask_path),
            "stats": stats, "hash": req.preview_hash, "prefix": prefix,
            "result_pattern": "^" + re.escape(prefix) + r".+_no\w+_\d+_seed\d+\.png$",
            "mask_pattern": "^" + re.escape(prefix) + r".+_mask(?:_edit)?\.png$"}


# ----------------------------------------------------------------------------- verify

class VerifyRequest(BaseModel):
    image: str
    result: str
    mask: str


@router.post("/verify")
def verify(req: VerifyRequest):
    """What actually changed, and whether it stayed where it was told to.

    `remove_object.py` composites the original back everywhere outside the feathered mask, so the
    honest test is not "are the files different" but "did the differences stay inside the feather".
    Both numbers are returned: changed inside the mask, and changed outside it - reported even
    when the answer is good, because "3.1% changed, all inside the mask" is the evidence that the
    tool did what it said.
    """
    src = _photo(req.image)
    out_p = _produced(req.result)
    msk_p = _produced(req.mask)
    original = Image.open(src).convert("RGB")
    result = Image.open(out_p).convert("RGB")
    if result.size != original.size:
        raise HTTPException(400, f"the result is {result.size[0]}x{result.size[1]} and the photo is "
                                 f"{original.size[0]}x{original.size[1]} - cannot compare them")
    mask = Image.open(msk_p).convert("L").resize(original.size, Image.NEAREST)
    a = np.asarray(original, np.int16)
    b = np.asarray(result, np.int16)
    changed = np.abs(a - b).max(2) > CHANGED_LEVEL

    import cv2

    on = np.asarray(mask) > 127
    feather = max(1, round(max(original.size) / 64)) * 3      # what feather() actually spreads over
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * feather + 1,) * 2)
    near = cv2.dilate(on.astype(np.uint8), k).astype(bool)

    total = changed.size
    n_changed = int(changed.sum())
    n_outside = int((changed & ~near).sum())
    n_in = int(on.sum())
    repainted = int((changed & on).sum())

    diff = Image.blend(original, Image.new("RGB", original.size, (0, 0, 0)), 0.55)
    diff.paste((255, 40, 40), (0, 0), Image.fromarray((changed * 255).astype(np.uint8)))
    diff_path = BASE / f"{_safe_name(out_p.name)}_changed_{uuid.uuid4().hex[:6]}.png"
    diff_path.parent.mkdir(parents=True, exist_ok=True)
    diff.save(diff_path)

    pct = lambda n: round(100 * n / max(1, total), 2)          # noqa: E731
    inside_pct, outside_pct = pct(n_changed - n_outside), pct(n_outside)
    verdict = (f"{pct(n_changed)}% of pixels changed, all of it inside the mask"
               if not n_outside else
               f"{pct(n_changed)}% of pixels changed, {outside_pct}% of the frame crept outside "
               f"the mask and its feather")
    return {
        "changed_pct": pct(n_changed), "changed_px": n_changed,
        "inside_pct": inside_pct, "outside_pct": outside_pct, "outside_px": n_outside,
        "feather_px": feather, "level": CHANGED_LEVEL,
        "mask_pct": pct(n_in), "mask_repainted_pct": round(100 * repainted / max(1, n_in), 1),
        "contained": n_outside == 0,
        "verdict": verdict,
        "size": list(original.size),
        "diff": _url(diff_path), "result": _url(out_p), "original": _url(src),
        "result_rel": _rel(out_p), "mask_rel": _rel(msk_p),
    }