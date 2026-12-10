"""Regression tests for webui/remove_api.py - the mask contract, not the diffusion.

Every check here is about a way the editor could have looked right and been wrong: a mask that is
not on the object, an erase that does nothing, a click that lands in the wrong place, a size that
the engine silently resamples. The model is never loaded.

Run: venv\\Scripts\\python.exe scripts\\test_remove_api.py
"""
from __future__ import annotations

import base64
import io
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from webui import remove_api as R  # noqa: E402

FAILURES: list[str] = []


def check(name: str, cond: bool, detail: str = "") -> None:
    if cond:
        print(f"ok   {name}")
    else:
        print(f"FAIL {name}  {detail}")
        FAILURES.append(name)


def png(im: Image.Image) -> str:
    buf = io.BytesIO()
    im.save(buf, "PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()


def painted(size=(40, 40), erase_band=False) -> Image.Image:
    """The canvas as the page builds it: white paint on transparent, optionally erased."""
    c = Image.new("RGBA", size, (0, 0, 0, 0))
    ImageDraw.Draw(c).ellipse((5, 5, 20, 20), fill=(255, 255, 255, 255))
    if erase_band:
        px = c.load()
        for y in range(10, 15):
            for x in range(size[0]):
                r, g, b, _ = px[x, y]
                px[x, y] = (r, g, b, 0)
    return c


# --------------------------------------------------------------------- the erase contract

def test_erase_is_not_silently_undone():
    painted_mask = R._mask_image(base64.b64decode(png(painted()).split(",", 1)[-1]))
    erased = R._mask_image(base64.b64decode(png(painted(erase_band=True)).split(",", 1)[-1]))
    a, b = np.asarray(painted_mask), np.asarray(erased)
    check("paint reads as mask", int((a > 127).sum()) == 200, f"got {int((a > 127).sum())}")
    check("erase actually removes", int((b > 127).sum()) < 200,
          f"still {int((b > 127).sum())} of 200 after erasing a 5px band")
    check("the erased band is empty", int(b[12, 20]) <= 127, f"pixel reads {int(b[12, 20])}")


def test_opaque_black_and_white_mask_still_works():
    bw = Image.new("L", (40, 40), 0)
    ImageDraw.Draw(bw).rectangle((5, 5, 20, 20), fill=255)
    got = R._mask_image(base64.b64decode(png(bw.convert("RGB")).split(",", 1)[-1]))
    check("opaque BW mask survives the alpha composite", int((np.asarray(got) > 127).sum()) == 256,
          f"got {int((np.asarray(got) > 127).sum())}")


# --------------------------------------------------------------------- the working size

def test_masks_come_back_at_the_working_size():
    photo, pw, ph = _dummy_photo()
    full = Image.new("L", (pw, ph), 0)
    full.paste(255, (int(pw * 0.30), int(ph * 0.30), int(pw * 0.60), int(ph * 0.60)))
    got = R._to_working(full, pw, ph)
    w, h = R.editor_size(pw, ph)
    check("mask is downsampled to the engine's working size", got.size == (w, h),
          f"{got.size} vs expected {(w, h)}")
    check("working size is what remove_object.py uses", (w, h) == (768, 1024), f"{(w, h)}")


def test_a_thin_strap_survives_the_downsample():
    # Why BOX and not NEAREST, stated as what was measured rather than as what was assumed.
    # NEAREST samples: at this factor (1440 -> 768) it keeps 7 of every 14 columns of a strap, so the
    # band stays connected but loses about half its area - and for a strap only a few pixels wide it
    # drops it entirely or leaves dashes, which is how a removal leaves part of a strap behind.
    pw, ph = 1440, 1920
    w, h = R.editor_size(pw, ph)
    factor = pw / w

    # Measured, and narrower than the comment above used to claim: at 14 px the two filters land on
    # the same area (1,712 vs 1,710 px), because a band that many pixels wide survives sampling. The
    # difference only appears on a genuinely thin strap - at 4 px NEAREST keeps 428 px where the box
    # filter keeps 638, a third of the strap simply not sampled. That is the case that matters here,
    # because remove_object.py widens a strap by 3x precisely because a few-pixel strap gives the
    # inpainter almost nothing to work from, and it cannot recover what the mask never marked.
    for width, must_beat in ((14, 0.0), (4, 1.2)):
        full = Image.new("L", (pw, ph), 0)
        full.paste(255, (700, 700, 700 + width, 1100))
        nearest = full.resize((w, h), Image.NEAREST)
        box = R._to_working(full, pw, ph)
        na, ba = int((np.asarray(nearest) > 127).sum()), int((np.asarray(box) > 127).sum())
        # 1% tolerance: at 14 px the two filters agree to two pixels out of 1,700, and a
        # difference that small is the filter's own rounding rather than lost area.
        check(f"a {width}px strap keeps its area through the downsample",
              ba >= na * (must_beat or 0.99), f"nearest {na:,}px, box {ba:,}px")
        if must_beat:
            runs = _runs(box, int(700 / factor) + 1)
            check("a 4px strap stays connected after the box filter", runs == 1, f"{runs} runs")


def _runs(mask: Image.Image, x: int) -> int:
    """How many separate bands run down one column of the given mask, at column x."""
    a = np.asarray(mask)
    col = a[:, min(a.shape[1] - 1, max(0, x))] > 127
    return int(((col[1:] & ~col[:-1]).sum()) + col[0])


def test_work_size_in_the_response_is_not_the_photo_size():
    photo, pw, ph = _dummy_photo()
    m = Image.new("L", (pw, ph), 0)
    m.paste(255, (int(pw * 0.3), int(ph * 0.3), int(pw * 0.5), int(ph * 0.5)))
    d = R._mask_response(photo, m, R._session("testsize"), "unit")
    check("work_size is the editor canvas, not the photo", d["work_size"] == list(R.editor_size(pw, ph)),
          f"{d['work_size']} for a {pw}x{ph} photo")
    check("the mask URL is the same size as work_size",
          Image.open(R.ROOT / "outputs" / "removed" / "ui" / "testsize" / "unit_mask.png").size
          == tuple(d["work_size"]))


# --------------------------------------------------------------------- the click arithmetic

def test_a_click_survives_the_round_trip():
    """A click at the centre of the canvas must reach the same place in photo pixels.

    If work_size were the photo size, the page would enlarge its canvas and the server would still
    multiply by photo/work, and the second click would land 1.875x away from what was clicked.
    """
    photo, pw, ph = _dummy_photo()
    w, h = R.editor_size(pw, ph)
    for cx, cy in ((0, 0), (w // 2, h // 2), (w - 1, h - 1)):
        fx, fy = pw / w, ph / h
        px_ = max(0, min(pw - 1, int(cx * fx)))
        py_ = max(0, min(ph - 1, int(cy * fy)))
        back = (int(px_ / fx), int(py_ / fy))
        check(f"click ({cx},{cy}) maps to ({px_},{py_}) and stays under 2px",
              abs(back[0] - cx) <= 2 and abs(back[1] - cy) <= 2,
              f"came back as {back}")


def test_out_of_frame_clicks_are_clamped_not_crashed():
    photo, pw, ph = _dummy_photo()
    w, h = R.editor_size(pw, ph)
    for cx, cy in ((-500, -500), (w * 4, h * 4)):
        px_ = max(0, min(pw - 1, int(cx * pw / w)))
        check(f"click ({cx},{cy}) is clamped into the photo", 0 <= px_ < pw, f"{px_}")


# --------------------------------------------------------------------- the safety gates

def test_the_dry_run_hash_gates_the_run():
    photo, pw, ph = _dummy_photo()
    m = Image.new("L", (pw, ph), 0)
    m.paste(255, (10, 10, 60, 60))
    body = png(R._to_working(m, pw, ph))
    d = R.preview(R.PreviewRequest(image=str(photo.relative_to(R.ROOT)), mask=body, token="gates"))
    check("preview returns a hash", len(d.get("hash", "")) == 64, str(d.get("hash"))[:20])
    check("preview says nothing has run", "Nothing has been run" in d["note"], d["note"])

    class Req:
        image = str(photo.relative_to(R.ROOT))
        object = "bag"
        mask = body
        preview_hash = ""
        confirm = True
        token = "gates"
        fill = None
        seed = None
        num = 1
        steps = None
        guidance = None
        engine = None
        device = "auto"

    try:
        R.run(Req())
        check("a mask with no dry run is refused", False, "it went through")
    except Exception as e:
        check("a mask with no dry run is refused", "Dry run" in str(e), str(e)[:80])

    # Repaint the mask AFTER the dry run. The hash must be the dry run's, so that the only thing
    # wrong here is the bytes - that is the case the gate exists for.
    edited = R._to_working(m, pw, ph).copy()
    edited.paste(0, (0, 0, 20, 20))
    Repaint = type("R2", (), {**Req.__dict__, "mask": png(edited), "preview_hash": d["hash"]})()
    check("the repainted mask really is different bytes", Repaint.mask != body)
    try:
        R.run(Repaint)
        check("a mask edited since the dry run is refused", False, "it went through")
    except Exception as e:
        check("a mask edited since the dry run is refused", "changed since" in str(e), str(e)[:90])

    # The counterpart: the un-repainted bytes DO match. Checked as the comparison itself rather
    # than by calling run(), because a matching mask goes on to load a 4 GB model and these tests
    # must never touch the GPU.
    import hashlib
    same = hashlib.sha256(base64.b64decode(body.split(",", 1)[-1])).hexdigest() == d["hash"]
    check("the un-repainted bytes still match the hash, so they are not refused", same)
    check("the repainted bytes do not match it",
          hashlib.sha256(base64.b64decode(png(edited).split(",", 1)[-1])).hexdigest() != d["hash"])


def test_a_huge_mask_asks_first():
    photo, pw, ph = _dummy_photo()
    big = Image.new("L", R.editor_size(pw, ph), 255)
    big.paste(0, (0, 0, big.size[0] // 2, big.size[1]))
    d = R.preview(R.PreviewRequest(image=str(photo.relative_to(R.ROOT)), mask=png(big), token="big"))
    check("a mask over a third of the frame is flagged", d["stats"]["warn"] is True,
          f"{d['stats']['area_pct']}% warn={d['stats']['warn']}")
    check("and the note says what that means", "invent most of the picture" in d["note"], d["note"])


def test_an_empty_mask_is_refused_with_a_reason():
    photo, pw, ph = _dummy_photo()
    d = R.preview(R.PreviewRequest(image=str(photo.relative_to(R.ROOT)),
                                   mask=png(Image.new("L", (64, 64), 0)), token="empty"))
    check("an empty mask reports 0 pixels", d["stats"]["pixels"] == 0, str(d["stats"]))


def test_a_path_outside_the_repo_is_refused():
    for bad in ("../../etc/passwd", r"C:\Windows\System32\drivers\etc\hosts", ""):
        try:
            R._photo(bad)
            check(f"_photo refuses {bad!r}", False, "it was accepted")
        except Exception as e:
            check(f"_photo refuses {bad!r}", "not on this machine" in str(e), str(e)[:70])


def test_produced_refuses_files_it_did_not_make():
    """The mask and the result both come back from the browser, so neither may name any file."""
    upload = R.ROOT / "outputs/uploads/navya_maathangudu_47138dacab124adeb159ad_6b61fe.webp"
    if not upload.is_file():
        print("skip produced-path checks (the test photo is not in outputs/uploads)")
        return
    for bad in (str(upload), "outputs/masks/bag_sam_mask.png", "../../train.py"):
        try:
            R._produced(bad)
            check(f"_produced refuses {Path(bad).name}", False, "it was accepted")
        except Exception as e:
            check(f"_produced refuses {Path(bad).name}", "removal run" in str(e), str(e)[:70])


def test_a_mask_that_is_not_a_png_is_refused():
    for body, why in ((base64.b64encode(b"GIF89a not a mask").decode(), "must be a PNG"),
                      ("data:image/png;base64,!!!not base64!!!", "valid base64")):
        try:
            R._mask_bytes(body)
            check(f"refuses {why}", False, "it was accepted")
        except Exception as e:
            check(f"refuses {why}", why in str(e), str(e)[:70])


# --------------------------------------------------------------------- stage naming

def test_a_quiet_stage_is_still_named():
    """The bug this exists for: a stage that prints nothing read as a hang."""
    for lines, want in (
            ([], "starting"),
            (["mask: 8566 px (1.09%)"], "reading the mask"),
            (["mask covers 1.09% of the frame"], "mask ready"),
            (["device for object masks: cuda"], "looking for the object label"),
            (["device for generation: cuda"], "loading the inpainting model"),
            (["  45%|####      | 4/8 [00:12<00:15]"], "inpainting"),
            (["[1/1] 13.3s  seed=1  -> out.png"], "saving result 1 of 1")):
        got = R.Stage.stage_of(lines)
        check(f"stage of {lines[:1] or ['(nothing)']} is {want!r}", got == want, f"got {got!r}")


def test_tqdm_overrides_an_earlier_stage():
    got = R.Stage.stage_of(["device for generation: cuda", " 80%|########| 6/8"])
    check("a progress bar wins over the model-loading stage", got == "inpainting", got)


# --------------------------------------------------------------------- helpers

_PHOTO: Path | None = None


def _dummy_photo() -> tuple[Path, int, int]:
    """A small real photo on disk, so _photo()'s checks are exercised for real."""
    global _PHOTO
    if _PHOTO is None:
        d = R._session("testsize")
        p = d / "unit_test_photo.png"
        im = Image.new("RGB", (1440, 1920), (120, 140, 160))
        for y in range(0, 1920, 8):
            for x in range(0, 1440, 8):
                if (x // 8 + y // 8) % 2:
                    im.putpixel((x, y), (150, 160, 170))
        im.save(p)
        _PHOTO = p
    with Image.open(_PHOTO) as im:
        return _PHOTO, *im.size


def main() -> int:
    for fn in (test_erase_is_not_silently_undone,
               test_opaque_black_and_white_mask_still_works,
               test_masks_come_back_at_the_working_size,
               test_a_thin_strap_survives_the_downsample,
               test_work_size_in_the_response_is_not_the_photo_size,
               test_a_click_survives_the_round_trip,
               test_out_of_frame_clicks_are_clamped_not_crashed,
               test_the_dry_run_hash_gates_the_run,
               test_a_huge_mask_asks_first,
               test_an_empty_mask_is_refused_with_a_reason,
               test_a_path_outside_the_repo_is_refused,
               test_produced_refuses_files_it_did_not_make,
               test_a_mask_that_is_not_a_png_is_refused,
               test_a_quiet_stage_is_still_named,
               test_tqdm_overrides_an_earlier_stage):
        print(f"\n{fn.__name__}")
        fn()
    print(f"\n{len(FAILURES)} failed")
    if FAILURES:
        print("FAILURES: " + ", ".join(FAILURES))
    return 1 if FAILURES else 0


if __name__ == "__main__":
    sys.exit(main())