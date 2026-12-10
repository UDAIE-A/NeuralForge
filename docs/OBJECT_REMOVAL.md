# Object removal: what works, what does not, and why

Use Image Studio to build and preview a mask before inpainting. The measurements
below record one local FLUX.2 klein 4B experiment on a beach photo with a canvas
tote, using a 1440 × 1920 source and seed 1446785920.

## Use the Remove tab

1. Follow the [Image Studio setup](USAGE.md#image-studio-web-ui), upload a photo
   in **Outfit**, then open **Remove**.
2. Pick the object type. Start with **Detect**, a SAM click, or a hand-painted
   mask. Inspect the entire object and use the brush or eraser to adjust it.
3. Select **Dry run** to review the red repaint region. Run another preview
   after editing the mask so the preview matches what will be submitted.
4. Run removal and inspect the result alongside the input and mask. The
   result view includes a check for changes outside the requested repaint area.

For a command-line run with a prepared mask:

```powershell
python scripts/remove_object.py photo.jpg bag --mask mask.png --engine flux --num 1
```

Use a white-on-black PNG mask where white selects pixels to repaint. The
default export directory is `outputs/removed/`. For automatic masking options
and diagnostic commands, see [Reproducing](#reproducing).

## What the beach photo showed

Growing the mask past the bag's edges removed the shoulder strap and
reconstructed the exposed shoulder. A wedge of the bag remained. The tests
below compare the effects of mask thickness, prompts, and engine choice.

## Mask thickness is the lever

FLUX encodes the masked crop at 1/8 scale, so a mask `W` px wide is about `W/8` latent pixels. It
generates coherent content across a masked region; give it a handful of latent pixels and it falls
back on the surrounding context — which is the beach already in the photo.

| mask | frame | pieces | thickest | latent px | repainted |
|---|---|---|---|---|---|
| exact SAM mask | 2.8% | 4 | 35 px | 4 | **0.0%** |
| grown 40 px | 5.7% | 2 | 77 px | 10 | **4.3%** |
| grown 70 px | 8.0% | 2 | 102 px | 13 | **3.3%** |
| solid rectangle | 14.4% | 1 | 210 px | 26 | **34.9%** |

"Repainted" is the share of mask pixels differing from the original by more than 32/255.

Growing helps up to a point and then stops: 70 px is worse than 40 px. So there is a usable band
around 60–100 px, not a "bigger is always better" rule.

`remove_object.py` now measures this at run time and warns when the mask is under 60 px, because
the failure otherwise looks like a successful run.

## The prompt is not the lever

Four prompts on the same mask, same crop, one model load, all embeddings encoded together:

| prompt | repainted |
|---|---|
| `a bright red wooden barn` | 0.0% |
| `bare shoulder and upper arm, natural skin, the background behind them` | 0.0% |
| `her bare shoulder and upper arm, natural skin in daylight, ...` | 0.0% |
| `empty beach, wet sand, sea, nothing there` | 0.0% |

That first prompt is the control: it reliably paints a barn into a masked rectangle (34.9% of a
210 px-thick rectangle changes). It does nothing on a 35 px mask. Prompt wording cannot manufacture
latent pixels.

There was a comment in `remove_object.py` claiming the fill wording caused a failure. It was wrong
and has been corrected to record this table.

## Segmentation: the model was the wrong tool

`segformer_b2_clothes` has a `bag` class (id 16). On this photo it returned **1,008–1,451 px, 0.33%
of frame, mostly strap fragments** — and none of the bag body. Its label map was trained on fashion
and handbag photography, and a plain canvas tote is not in it.

`scripts/sam_mask.py` (SAM 2.1, already in `checkpoints/`) with **box prompts** produced a correct
mask: bag body 71,354 px, strap 5,393 px, union 76,747 px = 2.78%, verified visually.

### Points do not work on this object; boxes do

Every point prompt attempted either missed the bag or grabbed the background:

| prompt | result |
|---|---|
| 3 points guessed from the photo | mask hugged the bag's left edge, body unmarked |
| 3 points aimed at tan-coloured pixels | 9.3% of frame, 159 pieces, **the beach was masked** |
| 2 boxes around the two pieces | **correct** — clean edges, arm and skirt excluded |

A point gives SAM no way to separate a low-contrast tan tote from tan sand. A box bounds the
object. If you must use points, sample the object's colour first rather than guessing coordinates
— `temp/probes/grid.py` renders a labelled coordinate grid for aiming.

## Bugs found and fixed

Real defects, each with a regression test:

- **`sam_mask.py --help` crashed** — `ValueError: incomplete format`. argparse runs help strings
  through `%`-formatting and one contained a bare `%`. The Studio probes `--help` to decide whether
  SAM is available, so this silently disabled the entire click-to-mask feature.
- **Right-click erase did nothing.** The browser sends RGBA; `destination-out` zeroes alpha but
  leaves white RGB behind, and `convert("L")` discards alpha. Measured: 200 px erased, all 200 read
  back as mask.
- **`/remove/sam` returned a bare 500** — `_photo()` returns a `Path` and the route asked it for
  `.width`.
- **`/remove/run` returned a bare 500** — `_launch()` returns a dict; `Stage(job.id)` raised
  `AttributeError` *after* the model was already queued.
- **Clicks were scaled twice** — `work_size` reported the photo size while the server divided by
  the working size, so the second click landed 1.875x off.
- **`--res 2048` was refused** — a stride guard `SystemExit`ed when the pipeline returned a
  different size. FLUX rescales anything over 1024x1024 down to fit; that is a deliberate downscale,
  not a rounding error.
- **A blurred mask was used as the composite's alpha.** `pipe.mask_processor.blur(...)` is for the
  pipeline's `mask_image` input only; used as the composite alpha it thins the mask and silently
  preserves the original in the thinned places.

`scripts/test_remove_api.py` — 47 checks, all passing.

## Engine comparison on the grown mask

Same mask (`grown40`, 5.7% of frame, 77 px thick), same seed, only `--engine` differs:

| engine | mask repainted | mean in mask | result |
|---|---|---|---|
| FLUX.2-klein 4B | 4.3% | 8.0 | **better.** Strap gone, shoulder reconstructed as clean skin; a wedge of bag body survives. |
| SD1.5 inpaint | 59.2% | 45.9 | **worse.** Bag replaced by a grey slab; her right shoulder and collarbone deleted. |

**Repainted percentage measures damage as readily as it measures success.** SD1.5's 59.2% looked
like a breakthrough on the number and was a visible regression on the image. Always look.

SD1.5 does take a real negative prompt (`NEGATIVE_REMOVE` names "bag, handbag, tote, strap"), which
FLUX cannot — so the natural guess is that SD1.5 wins here. It does not. It invents content rather
than continuing the surrounding scene, and at this mask size that produces grey rather than beach.

FLUX stays the default engine. `temp/probes/sd15/` holds the rejected result and
`temp/probes/sd15_zoom.png` shows the shoulder loss at 1:1.

## Honest limits

- **The bag body is not fully removed.** At grow 40 the shoulder strap and exposed shoulder came out
  well; a wedge of bag survives on her far side. Verified by eye, not assumed. SD1.5 removes it and
  destroys her shoulder doing so (see above), so this is a real limit of what is available here,
  not an unfixed bug.
- **`--grow 70` being worse than `--grow 40` is one observation on one seed** and may be noise. The
  thickness *threshold* is fitted to a single measurement too. Neither is a characterised limit of
  the model.
- **"Repainted percentage measures damage"** is the trap worth remembering: SD1.5 scored 14x higher
  than FLUX and was visibly worse.
- A strap pressed into skin leaves a mark no model can undo — the photo does not contain the
  information.

## Reproducing

```
venv\Scripts\python.exe scripts\removal_diagnose.py photo.jpg --mask mask.png --result out.png --grow 40
venv\Scripts\python.exe scripts\sam_mask.py photo.jpg --box x0,y0,x1,y1 --min-component 300 --out mask
venv\Scripts\python.exe scripts\remove_object.py photo.jpg bag --mask mask.png --out outputs\removed
```

`removal_diagnose.py` runs the checks cheapest-first and stops at the thickness line, which is
where the answer almost always is.
