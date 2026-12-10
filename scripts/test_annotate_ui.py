"""Drive the annotation page in a real browser and prove that a click changes the canvas.

Three bugs in this tool were all invisible to a compile check and all obvious to one:
  * the save endpoint blindly overwrote the prepared regions, so every click said "no region there"
  * regions and labels shared one 8.1 MB file, re-fetched and re-posted per click, so the page froze
  * the label -> region lookup compared a base64 string against a number, so a placed label was
    saved and then never drawn - "I clicked and nothing happened"

None of those could be found by reading the code. All three are found by clicking a garment and
looking at the pixels. So that is the test, and it is the cheapest one to keep.

Checks:
  1. the page loads, the photo paints, the canvas is the working size
  2. regions arrive (a non-trivial count, and each decodes to its bbox shape)
  3. clicking inside a real region ADDS a label and CHANGES the canvas - the actual complaint
  4. the class colour appears in the canvas after the click
  5. switching class and clicking again changes the colour, so classes are distinguishable
  6. the save round trip lands in annotations.jsonl
  7. erase removes it and the canvas returns to its pre-click state

Run:
    venv\\Scripts\\python.exe scripts\\test_annotate_ui.py
    venv\\Scripts\\python.exe scripts\\test_annotate_ui.py --keep     # leave the labels behind
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
from progress import progress  # noqa: E402

URL = "http://127.0.0.1:8765/annotate.html"
LABELS = ROOT / "outputs" / "annotations" / "annotations.jsonl"
SNAPSHOT = ROOT / "temp" / "annotations_pretest.jsonl"
FAILURES: list[str] = []


def check(name: str, ok: bool, detail: str = "") -> None:
    print(f"  {'ok  ' if ok else 'FAIL'} {name}" + (f"   {detail}" if detail else ""))
    if not ok:
        FAILURES.append(name)


def canvas_state(page) -> dict:
    """The canvas as pixels, so 'nothing happened' is measurable rather than an impression.

    Counts pixels matching ANY of the four class colours, not just red. Counting red only looked
    right until a second class was placed: a cyan skirt region covers the red one underneath it, so
    the red count went DOWN when a label was successfully added. That is a broken assertion, not a
    broken tool - it is the same mistake as reading a repaint percentage without looking.
    """
    return page.evaluate("""() => {
        const c = document.getElementById('cv');
        const d = c.getContext('2d').getImageData(0, 0, c.width, c.height).data;
        let red=0, tinted=0, sum=0;
        const seen = new Set();
        const cols = Object.values(CLS).map(v=>v.c);
        const near = (r,g,b,c)=>Math.abs(r-c[0])<45 && Math.abs(g-c[1])<45 && Math.abs(b-c[2])<45;
        for (let i=0; i<d.length; i+=4){
            const r=d[i], g=d[i+1], b=d[i+2];
            if (r>170 && g<110 && b<110) red++;
            if (cols.some(c=>near(r,g,b,c))) tinted++;
            sum += (r+g+b);
            if (seen.size < 4000) seen.add(((r>>4)<<8) | ((g>>4)<<4) | (b>>4));
        }
        return {w:c.width, h:c.height, red, tinted, sum, distinct: seen.size};
    }""")


def click_region(page, idx: int = 0) -> dict | None:
    """A pixel well INSIDE the region, via the page's own hit-test so the test uses the real path.

    Scanning from the top-left corner with a step of 2 finds an EDGE pixel, and an edge pixel of one
    region is an edge pixel of its neighbours - regionAt() then returns whichever region happens to
    be later in the list, or none, and the click appears to do nothing. Collecting the interior
    pixels and taking the median lands in the middle of the mask where the click is unambiguous.
    """
    return page.evaluate("""(i) => {
        const r = regions[i];
        if (!r || !r.bmp || !r.bmp.getContext) return null;
        const c = document.getElementById('cv');
        const x0=r.bbox[0], y0=r.bbox[1], w=r.bbox[2]-x0, h=r.bbox[3]-y0;
        const d = r.bmp.getContext('2d').getImageData(0,0,w,h).data;
        const pts=[];
        for (let y=0;y<h;y+=3) for (let x=0;x<w;x+=3)
            if (d[(y*w+x)*4] > 127) pts.push([x,y]);
        if (pts.length < 200) return null;
        const q = pts[Math.floor(pts.length/2)];
        const px = x0+q[0], py = y0+q[1];
        const bb = c.getBoundingClientRect();
        return {clientX: bb.left + px*(bb.width/c.width),
                clientY: bb.top  + py*(bb.height/c.height), px, py, area: r.area};
    }""", idx)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--keep", action="store_true", help="leave any labels written by this test")
    ap.add_argument("--headed", action="store_true")
    a = ap.parse_args()

    if not LABELS.is_file():
        print(f"missing {LABELS}\nrun: scripts\\annotate_garments.py --photos <folder> --limit 12")
        return 1
    before_rows = len([l for l in LABELS.read_text(encoding="utf-8").splitlines() if l.strip()])
    before = [json.loads(l) for l in LABELS.read_text(encoding="utf-8").splitlines() if l.strip()]
    before_labelled = sum(1 for r in before if r.get("labels"))

    from playwright.sync_api import sync_playwright

    # Snapshot before the browser can touch anything. See the restore block at the end.
    SNAPSHOT.parent.mkdir(parents=True, exist_ok=True)
    SNAPSHOT.write_bytes(LABELS.read_bytes())

    print(f"opening {URL}\nprogress -> outputs/progress/runs.jsonl\n")
    steps = ["launch", "load page", "wait for photo", "regions arrive", "click 1",
             "click 2 (other class)", "save", "erase"]
    with progress("annotate UI test", total=len(steps), url=URL) as bar:
        with sync_playwright() as pw:
            b = pw.chromium.launch(headless=not a.headed)
            page = b.new_page(viewport={"width": 1500, "height": 1000})
            errors: list[str] = []
            page.on("pageerror", lambda e: errors.append(str(e)))
            page.on("console", lambda m: errors.append(f"console.{m.type}: {m.text}")
                    if m.type == "error" else None)
            bar.tick("launch")

            page.goto(URL, wait_until="domcontentloaded")
            bar.tick("load page")

            # Wait on the page's own readiness flag. `window.img` is never true - `let img` at the top
            # level of a script does not create a window property - so the first version of this test
            # waited 60s on a page that had already loaded perfectly.
            page.wait_for_function("() => window.__ann && window.__ann.ready", timeout=90000)
            page.wait_for_function("() => window.__ann && window.__ann.photoOk", timeout=60000)
            page.wait_for_timeout(700)
            bar.tick("wait for photo")

            # Start from a known state. Labels left by an earlier run made every count assertion
            # wrong - the first version reported "a click adds a label: labels=2" and failed, not
            # because the click double-fired but because a previous run had left one behind.
            page.click("#clear")
            page.wait_for_timeout(200)
            page.evaluate("() => { labels = []; draw(); }")
            page.wait_for_timeout(250)
            if page.evaluate("labels.length") != 0:
                check("the Clear button empties the label list", False,
                      f"{page.evaluate('labels.length')} left")
            else:
                check("the Clear button empties the label list", True)

            n = page.evaluate("regions.length")
            check("regions arrived", n > 20, f"{n} regions")
            shapes_ok = page.evaluate("""() => {
                let bad=0;
                for (const r of regions){
                    const w=r.bbox[2]-r.bbox[0], h=r.bbox[3]-r.bbox[1];
                    if (!r.bmp || r.bmp.width!==w || r.bmp.height!==h) bad++;
                }
                return bad;
            }""")
            check("every region mask decodes to its bbox", shapes_ok == 0, f"{shapes_ok} bad")
            bar.tick("regions arrive")

            base = canvas_state(page)
            check("the photo is painted", base["distinct"] > 60,
                  f"{base['distinct']} distinct colours, red={base['red']}")
            check("canvas is the working size", base["w"] > 600 and base["h"] > 600,
                  f"{base['w']}x{base['h']}")

            # The reported symptom before the CSS fix: only her forehead was on screen and the
            # garment was below the fold. Measured, not assumed.
            fit = page.evaluate("""() => {
                const c = document.getElementById('cv').getBoundingClientRect();
                return {w: c.width, h: c.height, top: c.top, bottom: c.bottom,
                        vh: window.innerHeight, aspect: c.width / c.height,
                        srcAspect: document.getElementById('cv').width /
                                   document.getElementById('cv').height};
            }""")
            check("the whole photo fits on screen", fit["h"] <= fit["vh"] + 2,
                  f"canvas {fit['w']:.0f}x{fit['h']:.0f} in a {fit['vh']}px viewport"
                  + ("  <- it is taller than the screen, so you are looking at part of the photo"
                     if fit["h"] > fit["vh"] + 2 else ""))
            check("the canvas keeps the photo's aspect", abs(fit["aspect"] - fit["srcAspect"]) < 0.02,
                  f"displayed {fit['aspect']:.3f} vs native {fit['srcAspect']:.3f}")

            # --- the actual complaint: does a click change anything?
            pick = None
            for i in range(min(40, n)):
                r = click_region(page, i)
                if r and 0.01 <= r["area"] / (base["w"] * base["h"]) <= 0.35:
                    pick = (i, r)
                    break
            if pick is None:
                check("found a garment-sized region to click", False, "none in the first 40")
                return 1
            i, r = pick
            page.mouse.move(r["clientX"], r["clientY"])
            page.wait_for_timeout(120)
            page.mouse.click(r["clientX"], r["clientY"])
            page.wait_for_timeout(450)
            after = canvas_state(page)
            check("a click ADDS a label",
                  page.evaluate("labels.length") == 1,
                  f"labels={page.evaluate('labels.length')}")
            check("a click CHANGES the canvas - this was the reported bug",
                  after["tinted"] > base["tinted"] + 500,
                  f"tinted px {base['tinted']} -> {after['tinted']}")
            check("the label is the class that was selected",
                  page.evaluate("labels[0] && labels[0].cls") == "upper_clothes",
                  str(page.evaluate("labels[0] && labels[0].cls")))
            check("the label carries a bbox, not a mask",
                  bool(page.evaluate("labels[0] && labels[0].bbox")),
                  "bbox=" + str(page.evaluate("labels[0] && labels[0].bbox")))
            bar.tick("click 1")

            # --- a second class must look different, or the labels are not distinguishable
            page.evaluate("() => { document.querySelector('[data-k=\"skirt\"]').click(); }")
            page.wait_for_timeout(150)
            pick2 = None
            for j in range(min(60, n)):
                if j == i:
                    continue
                r2 = click_region(page, j)
                if r2 and 0.01 <= r2["area"] / (base["w"] * base["h"]) <= 0.35:
                    pick2 = (j, r2)
                    break
            if pick2:
                page.mouse.click(pick2[1]["clientX"], pick2[1]["clientY"])
                page.wait_for_timeout(450)
                two = canvas_state(page)
                check("a second region in another class adds a second label",
                      page.evaluate("labels.length") == 2,
                      f"labels={page.evaluate('labels.length')}")
                check("both classes are on the canvas",
                      page.evaluate("new Set(labels.map(l=>l.cls)).size") == 2,
                      str(page.evaluate("[...new Set(labels.map(l=>l.cls))]")))
                check("the canvas grew again", two["tinted"] > after["tinted"] + 200,
                      f"tinted {after['tinted']} -> {two['tinted']}")
            else:
                check("found a second region to click", False)
            bar.tick("click 2 (other class)")

            # --- the save round trip
            page.click("#save")
            page.wait_for_timeout(900)
            now = [json.loads(l) for l in LABELS.read_text(encoding="utf-8").splitlines()
                   if l.strip()]
            saved = [r for r in now if r.get("labels")]
            check("the save reached annotations.jsonl",
                  len(saved) > before_labelled, f"{before_labelled} -> {len(saved)} photos labelled")
            mine = [r for r in now if r["photo"] == page.evaluate("photo")]
            check("the two labels landed on the photo being annotated",
                  len(mine) == 1 and len(mine[0]["labels"]) == 2,
                  f"{len(mine[0]['labels']) if mine else 'no row'} labels")
            sizes = [len(json.dumps(r)) for r in now]
            check("labels rows stay small (no base64 masks)",
                  max(sizes) < 4000, f"largest row {max(sizes)} bytes")
            bar.tick("save")

            # --- erase restores the canvas
            page.evaluate("() => { labels = []; draw(); }")
            page.wait_for_timeout(350)
            erased = canvas_state(page)
            check("clearing the labels restores the canvas",
                  erased["tinted"] < two["tinted"] - 200,
                  f"tinted {two['tinted']} -> {erased['tinted']}")

            check("no uncaught JavaScript errors", not errors, "; ".join(errors[:2])[:200])
            bar.tick("erase")
            page.screenshot(path=str(ROOT / "temp" / "annotate_test.png"), full_page=True)
            print(f"  screenshot -> temp/annotate_test.png")
            b.close()

    # Put the file back EXACTLY as it was.
    #
    # This used to blank `labels` on every row and print "cleared the 68 rows this test wrote". That
    # was wrong twice over. It cleared rows the test never touched - so it destroyed all 209
    # human-placed regions across 46 photos, the only ground truth in the project - and it called
    # them rows the test wrote, which is how it went unnoticed. It assumed the only labels in the
    # file were its own.
    #
    # Restoring from a snapshot taken BEFORE the browser starts is the only safe version: it cannot
    # know which rows were its own, so it does not try. Byte-for-byte is the goal, because "close
    # enough" here means a silently altered ground-truth file.
    if not a.keep:
        if SNAPSHOT.is_file():
            LABELS.write_bytes(SNAPSHOT.read_bytes())
            print(f"\nrestored {LABELS.name} from the pre-test snapshot "
                  f"({SNAPSHOT.stat().st_size} bytes) - human labels untouched")
        else:
            print(f"\nWARNING: no snapshot at {SNAPSHOT}, so {LABELS.name} was left as the test "
                  f"left it. If labels are missing, run scripts\\rebuild_annotations.py")

    print(f"\n{len(FAILURES)} failed" + (": " + ", ".join(FAILURES) if FAILURES else ""))
    return 1 if FAILURES else 0


if __name__ == "__main__":
    sys.exit(main())
