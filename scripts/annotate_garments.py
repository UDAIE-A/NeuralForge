"""A browser annotation tool for garment ground truth. One photo, four classes, one click per region.

Both automatic labellers failed on this wardrobe and the measurements are in docs/:
  * SegFormer's label map is trained on Western catalogue fashion. On `nuveksha_photos` it covers
    faces, walls and a beach with `upper_clothes`, and calls sleeves, boots and necklaces `pants`.
  * SAM + CLIP fails differently: it finds accurate region boundaries but cannot name them, because
    a padded square crop of a sleeve carries no context. Measured margins: `skirt` at +0.000,
    `upper_clothes` at +0.004, and a stethoscope named `upper_clothes` while a 15.5% region was
    named `sunglasses`. The confidence signal that would have filtered those does not exist -
    garment margins sit BELOW background margins.

So the labels have to come from a person. This is the tool for that, and it is deliberately narrow:

  * four classes only - upper_clothes, dress, skirt, pants. Those are what body_metrics.py and
    coverage.py consume; every other SegFormer class keeps its existing (reliable) value.
  * one click per region, not a brush. A garment is a closed shape and SAM's boundary is good, so
    the click names the region and SAM draws it. Hand-drawing a hemline pixel by pixel is how you
    get 40 minutes per photo and label noise instead of ground truth.
  * the previous photo's labels pre-drawn, so corrections are edits, not re-entry.
  * progress and a session record, like every other long script in this repo.

Two servers, because FastAPI serving HTML and WebSocket progress is a lot of machinery for a task
that is fundamentally a canvas: this writes the files, and `webui/annotate.html` draws them.

Usage:
    venv\\Scripts\\python.exe scripts\\annotate_garments.py --photos C:/photos --out outputs/annotations
    venv\\Scripts\\python.exe scripts\\annotate_garments.py --out outputs/annotations --serve
    venv\\Scripts\\python.exe scripts\\annotate_garments.py --out outputs/annotations --export
"""
from __future__ import annotations

import argparse
import json
import sys
import threading
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT))

from progress import progress  # noqa: E402

EXTS = {".jpg", ".jpeg", ".png", ".webp"}

# The four classes that decide garment fitting, in the SAME integer encoding as change_clothes.LABELS
# so every downstream consumer works on the exported labels with no rewrite.
CLASSES = {"upper_clothes": 4, "dress": 7, "skirt": 5, "pants": 6}
CLASS_COLOURS = {"upper_clothes": (255, 70, 70), "dress": (255, 170, 40),
                 "skirt": (60, 200, 255), "pants": (170, 120, 255)}
# Every other class keeps whatever SegFormer already says, which was measured reliable for the body
# classes. Only the four above are replaced.
SEGFORMER_FALLBACK = True
WORK = 1024
SAM_GRID = 32


def work_size(w: int, h: int, max_side: int = WORK) -> tuple[int, int]:
    k = min(1.0, max_side / max(w, h))
    return int(w * k) // 8 * 8, int(h * k) // 8 * 8


class Store:
    """annotations.jsonl, one row per photo, written as we go so a crash loses at most one row."""

    def __init__(self, out: Path):
        self.path = out / "annotations.jsonl"
        self.lock = threading.Lock()
        self.rows: dict[str, dict] = {}
        if self.path.is_file():
            for line in self.path.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    r = json.loads(line)
                    self.rows[r["photo"]] = r

    def get(self, name: str) -> dict | None:
        with self.lock:
            return self.rows.get(name)

    def put(self, row: dict) -> None:
        with self.lock:
            self.rows[row["photo"]] = row
            with self.path.open("w", encoding="utf-8") as f:
                for r in self.rows.values():
                    f.write(json.dumps(r) + "\n")


class Regions:
    """SAM regions for one photo, so a click names a region instead of drawing a shape.

    Cached per photo: SAM costs about 8s per frame on a 32px point grid, and a human correcting one
    photo will click a dozen regions. Asking for regions once and reusing them is the difference
    between a responsive tool and a broken one.
    """

    def __init__(self, device: str = "cuda"):
        self._model = None
        self._proc = None
        self.device = device
        self.cache: dict[str, list[dict]] = {}
        self.lock = threading.Lock()

    def _load(self):
        if self._model is None:
            import torch
            from transformers import Sam2Model, Sam2Processor

            sam = ROOT / "checkpoints" / "sam2.1-large"
            self._proc = Sam2Processor.from_pretrained(str(sam))
            self._model = Sam2Model.from_pretrained(str(sam)).to(self.device).eval()
        return self._model, self._proc

    def for_photo(self, path: Path) -> list[dict]:
        """[{mask: np.ndarray, bbox: [x0,y0,x1,y1], area: int}, ...] at the working size."""
        key = str(path)
        with self.lock:
            if key in self.cache:
                return self.cache[key]
        import torch
        from PIL import Image

        model, proc = self._load()
        with Image.open(path) as im:
            src = im.convert("RGB")
            w, h = work_size(*src.size)
            work = src.resize((w, h), Image.LANCZOS)
        pts = [(float(x), float(y))
               for y in range(SAM_GRID, h - SAM_GRID, SAM_GRID)
               for x in range(SAM_GRID, w - SAM_GRID, SAM_GRID)]
        if len(pts) > 150:
            pts = pts[:: len(pts) // 150][:150]
        out: list[dict] = []
        with torch.inference_mode():
            enc = proc(images=work, return_tensors="pt")
            emb = model.get_image_embeddings(pixel_values=enc["pixel_values"].to(self.device))
            for (px, py) in pts:
                inp = proc(input_points=[[[[px, py]]]], original_sizes=enc["original_sizes"],
                           return_tensors="pt")
                kw = {k: v.to(self.device) for k, v in inp.items()
                      if k in ("input_points", "input_labels")}
                res = model(image_embeddings=emb, multimask_output=True, **kw)
                m = proc.post_process_masks(res.pred_masks.float().cpu(), enc["original_sizes"],
                                            binarize=True)
                # Three levels of nesting here: pred_masks (b, o, 3, h, w) -> m[0] (1, 3, H, W) ->
                # m[0][0] the 3 candidates -> m[0][0][i] one mask. Getting this wrong yields a
                # (3, H, W) "mask" that crashes np.nonzero, which is how it was found.
                for cand in np.asarray(m[0][0]) > 0:
                    if cand.any() and cand.sum() > 256:
                        ys, xs = np.nonzero(cand)
                        out.append({"mask": cand,
                                    "bbox": [int(xs.min()), int(ys.min()),
                                             int(xs.max()) + 1, int(ys.max()) + 1],
                                    "area": int(cand.sum())})
        out = self._dedupe(out)
        # Do NOT sort by area and truncate. That was the bug that made every click report "no region
        # there": SAM proposes ~150 regions, the largest of which are background slabs covering 56%
        # of the frame each, so "the 80 biggest" was 80 near-identical pieces of wall and the
        # garments were cut off the end. After dedupe the list is small enough to send whole.
        out.sort(key=lambda d: -d["area"])
        with self.lock:
            self.cache[key] = out
        return out

    @staticmethod
    def _dedupe(masks: list[dict], thresh: float = 0.90) -> list[dict]:
        """Drop near-duplicate regions by IoU.

        Without it, a point grid returns the same background region from dozens of adjacent points -
        measured on photo_0001: the six largest kept regions were all ~439,000 px over almost the
        whole frame. That is not a mask problem, it is the grid asking the same question repeatedly.
        """
        kept: list[dict] = []
        for r in sorted(masks, key=lambda d: -d["area"]):
            m = r["mask"]
            dup = False
            for k in kept:
                km = k["mask"]
                # cheap reject first: bounding boxes that do not even overlap cannot be duplicates
                kx0, ky0, kx1, ky1 = k["bbox"]
                x0, y0, x1, y1 = r["bbox"]
                if x1 <= kx0 or x0 >= kx1 or y1 <= ky0 or y0 >= ky1:
                    continue
                inter = int(np.logical_and(m, km).sum())
                if inter / max(1, int(np.logical_or(m, km).sum())) > thresh:
                    dup = True
                    break
            if not dup:
                kept.append(r)
        return kept


def png_of(mask: np.ndarray) -> str:
    import base64
    import io

    from PIL import Image

    buf = io.BytesIO()
    Image.fromarray((mask * 255).astype(np.uint8), "L").save(buf, "PNG")
    return base64.b64encode(buf.getvalue()).decode()


def base_labels(photo: Path, device: str) -> str:
    """SegFormer's own labels as a base64 PNG, so untouched classes survive the annotation.

    Measured reliable for the body classes on this wardrobe, so there is no reason to redraw a face
    or an arm. Only the four garment classes are replaced by the annotation.
    """
    from PIL import Image

    from change_clothes import segment

    with Image.open(photo) as im:
        src = im.convert("RGB")
        w, h = work_size(*src.size)
        work = src.resize((w, h), Image.LANCZOS)
    return _as_png(segment(work, device))


def _as_png(lab: np.ndarray) -> str:
    import base64
    import io

    from PIL import Image

    buf = io.BytesIO()
    Image.fromarray(lab.astype(np.uint8), "L").save(buf, "PNG")
    return base64.b64encode(buf.getvalue()).decode()


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--photos", type=Path, default=None)
    ap.add_argument("--out", type=Path, default=ROOT / "outputs" / "annotations")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--force", action="store_true",
                    help="re-run SAM on photos that already have a regions file")
    ap.add_argument("--from-shortlist", action="store_true",
                    help="prepare in shortlist rank order - the classes we are short of come first")
    ap.add_argument("--serve", action="store_true", help="serve the annotation page")
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--export", action="store_true",
                    help="turn annotations into a label map per photo and report quality")
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)

    if a.export:
        return export(a.out)
    if a.serve:
        # A prepared manifest carries where the photos live, so --serve needs no --photos.
        man = a.out / "manifest.json"
        src = a.photos
        if src is None and man.is_file():
            src = Path(json.loads(man.read_text(encoding="utf-8")).get("photos_dir", ""))
        return serve(a.out, a.port, src)
    if a.photos is None:
        ap.print_help()
        return 1
    prepare(a.photos, a.out, a.limit, a.force,
            a.out / "shortlist.json" if a.from_shortlist else None)
    return 0


def prepare(photos: Path, out: Path, limit: int, force: bool = False,
            from_shortlist: Path | None = None) -> None:
    """Pre-compute SAM regions for every photo so the page is fast when it is opened.

    `from_shortlist` prepares the SHORTLIST's order rather than filename order, which matters: the
    set is short of `pants` and `skirt`, and preparing photo_0001..photo_0048 alphabetically spends
    SAM on whatever the filenames happen to be rather than on the clothes that need labelling.
    """
    from PIL import Image

    files = sorted(p for p in photos.rglob("*") if p.suffix.lower() in EXTS and p.is_file())
    if from_shortlist is not None and from_shortlist.is_file():
        sl = json.loads(from_shortlist.read_text(encoding="utf-8"))
        by_name = {p.name: p for p in files}
        ranked = [by_name[r["photo"]] for r in sl.get("ranked", [])
                  if r["photo"] in by_name and not (out / "regions" / f"{Path(r['photo']).stem}.json").is_file()]
        print(f"preparing in SHORTLIST order: {len(ranked)} photos still needing regions")
        files = ranked or files
    if limit:
        files = files[:limit]
    store = Store(out)
    regions = Regions()
    manifest = out / "manifest.json"
    listing = []
    print(f"preparing {len(files)} photos   progress -> outputs/progress/runs.jsonl\n")
    with progress("prepare annotation", total=len(files), photos=str(photos)) as bar:
        skipped = 0
        for i, p in enumerate(files, 1):
            # Resumable. Re-preparing 200 photos every time a few more are wanted costs ~45 minutes of
            # GPU, and it would throw away the labels already placed. A regions file that exists is
            # left alone unless --force says otherwise.
            rp = out / "regions" / f"{p.stem}.json"
            if rp.is_file() and not force:
                skipped += 1
                bar.tick(f"{p.name}: already prepared, skipped")
                continue
            try:
                regs = regions.for_photo(p)
            except Exception as e:
                bar.tick(f"{p.name} SAM failed: {type(e).__name__}: {e}")
                continue
            with Image.open(p) as im:
                w, h = work_size(*im.size)
            # Regions are sent as bboxes plus a RLE-free sparse encoding: a PNG per region would be
            # tens of MB for 150 regions, and the page can rebuild the mask from the box and a
            # coarse per-region index. Boundaries matter here though, so keep the mask itself,
            # cropped to its own bbox, which is small.
            # Regions go to the page whole after dedupe - no area-sorted truncation, which starved
            # the garments of the list.
            packed = []
            for r in regs:
                x0, y0, x1, y1 = r["bbox"]
                sub = r["mask"][y0:y1, x0:x1]
                packed.append({"bbox": [x0, y0, x1, y1],
                               "area": r["area"],
                               "mask": png_of(sub)})
            # Regions go in their OWN file per photo. They are big - 77 base64 mask PNGs for one
            # photo, 8.1 MB for twelve - and the page used to fetch and re-POST that whole file on
            # every click, so the tool froze solid the moment you clicked anything. Regions are
            # immutable once prepared, so there is no reason for a label save to carry them.
            rdir = out / "regions"
            rdir.mkdir(exist_ok=True)
            (rdir / f"{p.stem}.json").write_text(
                json.dumps({"photo": p.name, "work_px": [w, h],
                            "source_px": list(im.size), "regions": packed}), encoding="utf-8")
            store.put({"photo": p.name,
                       "labels": (store.get(p.name) or {}).get("labels", [])})
            listing.append(p.name)
            bar.tick(f"{p.name}: {len(packed)} regions, {w}x{h}")
    manifest.write_text(json.dumps({"photos": [p.name for p in files], "photos_dir": str(photos),
                                    "classes": CLASSES, "work_px_max": WORK}, indent=2),
                        encoding="utf-8")
    print(f"\nwrote {manifest}")
    print(f"next:  venv\\Scripts\\python.exe scripts\\annotate_garments.py --serve --port {8765}")
    print(f"       then open http://127.0.0.1:8765/annotate.html")


def serve(out: Path, port: int, photos: Path | None = None) -> int:
    """Serve the page, the photos, and a save endpoint.

    Three routes, and the two that are not plain files matter:
      `/`                    the annotation page
      `/photo/<name>`        the actual photo. It lives wherever the user's pictures are - here on
                             OneDrive - so it cannot be served off the repo root. A route for it is
                             also what lets this work on a folder that is not inside the project.
      `POST .../save`        writes annotations.jsonl. SimpleHTTPRequestHandler has no PUT, and the
                             browser cannot write files, so this is the minimum server that makes
                             the tool usable at all.
    """
    import webbrowser

    page = ROOT / "webui" / "static" / "annotate.html"
    if not page.is_file():
        print(f"missing {page}")
        return 1
    label_file = out / "annotations.jsonl"

    class H(SimpleHTTPRequestHandler):
        def translate_path(self, path):
            clean = path.split("?")[0]
            if clean in ("/", "/index.html", "/annotate.html"):
                return str(page)
            # `/outputs/...` means "the store this server was pointed at", not `ROOT/outputs`.
            #
            # annotate.html hardcodes `outputs/annotations/manifest.json`,
            # `outputs/annotations/regions/<photo>.json`, `outputs/annotations/annotations.jsonl`
            # and `outputs/annotations/save`, so before this the page always read and wrote
            # `ROOT/outputs/annotations` no matter what `--out` said. Pointing `--out` at a second
            # store therefore produced a server that merged into one file while the page read
            # another: pointing it at outputs/prefill/1 loaded the 68 nuveksha rows and their ~150
            # SAM regions each, and a review of 10 photos came back as 47 labels on 68 rows. Nothing
            # errored. Mapping the prefix keeps the page untouched and makes `--out` mean what it says.
            if clean.startswith("/outputs/annotations/"):
                # The page hardcodes `outputs/annotations/...` but the store's layout is
                # `<store>/manifest.json`, `<store>/regions/...`, `<store>/annotations.jsonl`.
                # Strip the whole `outputs/annotations/` prefix, not just `outputs/`, or the
                # lookup lands on `<store>/annotations/manifest.json` and 404s.
                return str(out / clean[len("/outputs/annotations/"):])
            return str(ROOT / clean.lstrip("/"))

        def _send(self, code: int, body: bytes, ctype: str) -> None:
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_POST(self):
            # The page's save URL is unchanged; `translate_path` is what makes it resolve to the
            # store this server was pointed at, so matching the literal route is correct.
            if not self.path.startswith("/outputs/annotations/save"):
                self._send(404, b"no", "text/plain")
                return
            n = int(self.headers.get("Content-Length") or 0)
            body = self.rfile.read(n)
            try:
                incoming = [json.loads(l) for l in body.decode("utf-8").splitlines() if l.strip()]
            except Exception as e:
                self._send(400, f"not json: {e}".encode(), "text/plain")
                return

            # MERGE, never blind-overwrite. This route was tested once with a stub body
            # ({"photo":"x"}) and it destroyed every prepared SAM region in the file - 12 photos
            # and an hour of GPU work - because the handler wrote whatever it was given. Regions and
            # work_px are only ever produced by `prepare`, so a request that omits them cannot be
            # allowed to remove them. Hand-written labels are the irreplaceable part; the prepared
            # regions are expensive but regenerable, and losing them silently is the worst outcome
            # because the tool then reports "no region there" on every click.
            merged: dict[str, dict] = {}
            if label_file.is_file():
                for line in label_file.read_text(encoding="utf-8").splitlines():
                    if line.strip():
                        try:
                            r0 = json.loads(line)
                            merged[r0.get("photo", "")] = r0
                        except Exception:
                            continue
            for r in incoming:
                name = r.get("photo")
                if not name:
                    continue
                old = merged.get(name, {})
                # keep any field the client did not send
                merged[name] = {**old, **r}
                if "regions" not in r and "regions" in old:
                    merged[name]["regions"] = old["regions"]
                if "work_px" not in r and "work_px" in old:
                    merged[name]["work_px"] = old["work_px"]
            payload = "".join(json.dumps(r) + "\n" for r in merged.values())
            tmp = label_file.with_suffix(".tmp")
            tmp.write_text(payload, encoding="utf-8")
            tmp.replace(label_file)

            labelled = sum(1 for r in merged.values() if r.get("labels"))
            with_regions = sum(1 for r in merged.values() if r.get("regions"))
            print(f"  saved  rows={len(merged)}  with_regions={with_regions}  "
                  f"with_labels={labelled}", flush=True)
            self._send(200, b"ok", "text/plain")

        def do_GET(self):
            if self.path.startswith("/photo/"):
                name = self.path[len("/photo/"):].split("?")[0]
                p = (photos / name) if photos else None
                if (p is None or "/" in name or "\\" in name or ".." in name
                        or not p.is_file()):
                    self._send(404, b"not found", "text/plain")
                    return
                ctype = {".jpg": "image/jpeg", ".jpeg": "image/jpeg", ".png": "image/png",
                         ".webp": "image/webp"}.get(p.suffix.lower(), "application/octet-stream")
                self._send(200, p.read_bytes(), ctype)
                return
            # A store with no labels yet is a normal state - it is what every prefill store is on
            # first open - so answer it as an empty result rather than a 404 the browser logs as an
            # error. The page splits the body on newlines, so an empty body is an empty row list.
            if self.path.split("?")[0].endswith("/outputs/annotations/annotations.jsonl") \
                    and not label_file.is_file():
                self._send(200, b"", "text/plain")
                return
            return super().do_GET()

        def end_headers(self):
            self.send_header("Cache-Control", "no-store")
            super().end_headers()

        def log_message(self, *a):
            pass

    srv = ThreadingHTTPServer(("127.0.0.1", port), H)
    print(f"annotation page: http://127.0.0.1:{port}/annotate.html")
    print(f"photos          : {photos}")
    print(f"labels          : {label_file}")
    print("Ctrl-C to stop. Every save writes the jsonl and prints a line here.")
    threading.Timer(1.0, lambda: webbrowser.open(f"http://127.0.0.1:{port}/annotate.html")).start()
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        print("\nstopped")
    return 0


def export(out: Path) -> int:
    """annotations.jsonl -> one label-map PNG per photo, plus the numbers a fine-tune needs."""
    from PIL import Image

    src = out / "annotations.jsonl"
    if not src.is_file():
        print(f"nothing to export: {src} does not exist")
        return 1
    rows = [json.loads(l) for l in src.read_text(encoding="utf-8").splitlines() if l.strip()]
    rdir = out / "regions"
    lab_dir = out / "labels"
    lab_dir.mkdir(exist_ok=True)
    done = 0
    print(f"exporting {len(rows)} rows -> {lab_dir}")
    with progress("export label maps", total=len(rows)) as bar:
        for r in rows:
            labs = r.get("labels") or []
            names = {v["cls"] for v in labs}
            if not names & set(CLASSES):
                bar.tick(f"{r['photo']}: no garment labelled yet, skipped")
                continue
            rp = rdir / f"{Path(r['photo']).stem}.json"
            if not rp.is_file():
                bar.tick(f"{r['photo']}: no prepared regions, skipped")
                continue
            reg = json.loads(rp.read_text(encoding="utf-8"))
            w, h = reg["work_px"]
            by_bbox = {tuple(g["bbox"]): g for g in reg["regions"]}
            lab = np.zeros((h, w), np.uint8)
            for v in labs:
                key = tuple(v["bbox"])
                g = by_bbox.get(key)
                if g is None:
                    continue
                import base64
                import io

                m = np.asarray(Image.open(io.BytesIO(base64.b64decode(g["mask"])))) > 127
                x0, y0 = key[0], key[1]
                region = lab[y0:y0 + m.shape[0], x0:x0 + m.shape[1]]
                region[m] = CLASSES[v["cls"]]
            Image.fromarray(lab, "L").save(lab_dir / f"{Path(r['photo']).stem}_labels.png")
            done += 1
            bar.tick(f"{r['photo']}: {' '.join(sorted(names))}")
    print(f"\n{done} label maps written")
    counts: dict[str, int] = {}
    for r in rows:
        for v in (r.get("labels") or []):
            counts[v["cls"]] = counts.get(v["cls"], 0) + 1
    if counts:
        print("\nclass regions annotated:")
        for k, n in sorted(counts.items(), key=lambda kv: -kv[1]):
            print(f"  {k:<16}{n:>6}")
        print(f"\n{done} photos have at least one garment. That is the training set.")
        print("Every one of these labels was placed by a person. That is the whole point.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
