"""Inspect API - the body-measurement review tab on the Image Studio page.

Mounted by webui/server.py under /inspect; the UI is the Inspect tab in webui/static/image.html.
Every number here comes from scripts/inspection.py, which owns the cache, the thresholds and the
notes file, so this router only moves JSON between the browser and that service. Nothing is
measured in-process: a rebuild is handed to a background thread by start_build() and the browser
polls until STATE["busy"] clears.

The one judgement call here is the device. The outfit tab offers a picker; this one does not, so
it asks the shared helper for the CPU explicitly - a rebuild over a hundred photos should never
take the card out from under a job that is already running.
"""

from __future__ import annotations

import sys
from pathlib import Path

from fastapi import APIRouter, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel

ROOT = Path(__file__).resolve().parent.parent
SCRIPTS = ROOT / "scripts"
if str(SCRIPTS) not in sys.path:                 # inspection.py imports its own siblings by name
    sys.path.insert(0, str(SCRIPTS))

import inspect_failures as ifx  # noqa: E402  (CHECKS - the failure codes, in badge order)
import inspection  # noqa: E402  (the service: cache, thresholds, notes)

router = APIRouter(prefix="/inspect")
PARSERS = ("segformer", "sapiens")
TARGETS = ("fit", "body")
IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".webp"}     # render() writes PNGs; the rest is for a hand-placed file


def _device() -> str:
    """The device a rebuild runs on. CPU, asked for explicitly - see the module docstring."""
    from devices import pick_device  # noqa: PLC0415  (imports torch, and only when a build starts)
    return pick_device("cpu", stage="body measurements")


def _ranges() -> dict:
    """RANGES as JSON arrays, because that is how the page reads a slider's min, max and step."""
    return {k: list(v) for k, v in inspection.RANGES.items()}


# ----------------------------------------------------------------------------- read

@router.get("/photos")
def photos():
    """The whole cache plus the numbers the sliders need. Polled while a build runs, so it also
    carries STATE - `busy` is what the UI is waiting on."""
    return {"state": dict(inspection.STATE), "data": inspection.cached(),
            "defaults": dict(inspection.DEFAULTS), "ranges": _ranges(),
            # the ordered failure codes, so the UI can label a chip per check and number the list
            # the same way the rendered PNG does. Duplicating this list in the page would drift.
            "checks": [list(c) for c in ifx.CHECKS],
            "notes_file": str(inspection.NOTES)}


@router.get("/photo/{name}")
def photo(name: str):
    """One photo, summarised, with the notes written against it."""
    p = inspection.photo(name)
    if p is None:
        raise HTTPException(404, f"no photo called {name} in the cache")
    return {"photo": p, "notes": inspection.notes_for(name)}


@router.get("/notes")
def notes():
    """Every note ever written, newest last. The grid counts them per photo."""
    return inspection.all_notes()


@router.get("/img/{name}")
def img(name: str):
    """A rendered photo. The name comes from the browser, so it is resolved and checked against
    OUT before anything is opened."""
    out = inspection.OUT.resolve()
    target = (inspection.OUT / name).resolve()
    # resolved before opening: a name from the browser must not be able to name anything outside
    # OUT, and the extension keeps the notes file and the cache out of an image route
    if (not target.is_relative_to(out) or target.suffix.lower() not in IMAGE_EXTS
            or not target.is_file()):
        raise HTTPException(404, "no such image")
    return FileResponse(target)


# ----------------------------------------------------------------------------- write

class RemeasureRequest(BaseModel):
    parser: str = "segformer"
    target: str = "fit"
    thresholds: dict | None = None


@router.post("/remeasure")
def remeasure(req: RemeasureRequest):
    """Measure every photo again with these thresholds. Runs in the background: the answer is
    `started`, and the browser polls /photos for STATE until it settles."""
    if req.parser not in PARSERS:
        raise HTTPException(400, f"parser must be one of {PARSERS}")
    if req.target not in TARGETS:
        raise HTTPException(400, f"target must be one of {TARGETS}")
    started = inspection.start_build(req.parser, req.target, _device(), req.thresholds)
    if started.get("started"):
        started["parser"], started["target"] = req.parser, req.target
    return started


class NoteRequest(BaseModel):
    photo: str
    target: str | None = None
    note: str = ""
    thresholds: dict | None = None


@router.post("/note")
def note(req: NoteRequest):
    """Append one note against a photo. `add_note` refuses an empty note; that refusal is a 400
    here rather than a traceback in the browser."""
    if not req.photo.strip():
        raise HTTPException(400, "which photo is this about?")
    if not req.note.strip():
        raise HTTPException(400, "the note is empty")
    return inspection.add_note(req.photo, req.note, req.target, req.thresholds)
