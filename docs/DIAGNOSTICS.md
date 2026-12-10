# Diagnostics

Tools for answering "did that work?" and "why not?" without re-deriving anything. Every one of
these was written because a throwaway probe answered a question that came up twice, and the second
time it was not obvious which probe to reach for.

## The rule they all enforce

**Every number this project prints has, at least once, been consistent with a visibly wrong result.**

Measured on the beach photo: SD1.5 repainted 59.2% of the mask where FLUX repainted 4.3%. Every
metric said SD1.5 had won. Looking at it, SD1.5 had replaced the bag with a grey slab and deleted
her right shoulder. So each tool here renders an image, and the image is the deliverable.

The second rule: **a check that cannot fail is decoration.** Each tool below exits non-zero or prints
a VERDICT line. `verify_edit.py` gates on a leak; `removal_diagnose.py` names the usual cause before
you spend a diffusion run.

## Quick tools — seconds, load nothing

### `verify_edit.py` — did it change what it was told to change?

```
venv\Scripts\python.exe scripts\verify_edit.py photo.jpg result.png --mask mask.png --sheets
```

Three checks in one pass, because you want all of them before believing a result:

- **repaint** — how much of the mask actually changed, plus the mask's thickness in latent pixels.
  Prints a warning that a high number is not proof of good.
- **leak** — did anything change *outside* the mask? Scattered single pixels at a few levels are
  `match_grain()` working as designed; a contiguous patch is a halo. Exits non-zero on a real leak.
- **halo** — cluster sizes for the far pixels, to tell grain from a visible rim.

### `probe_kit.py` — put the images next to each other

```
venv\Scripts\python.exe scripts\probe_kit.py photo.jpg --mask mask.png --result out.png --diff
venv\Scripts\python.exe scripts\probe_kit.py photo.jpg --result out.png --zoom 0.68,0.58,1.0,1.0
venv\Scripts\python.exe scripts\probe_kit.py photo.jpg --grid
```

- `--diff` heat map of `|new-old|`, with the mask beside it. This is the single most useful view: on
  the beach photo it showed at a glance that the shoulder had changed a lot and the bag body barely,
  which is exactly where the wedge survived.
- `--zoom` / `--bbox` 1:1 crops. The only view that settles "is it actually gone?"
- `--grid` labelled coordinate grid, so a click is aimed rather than guessed. Guessing put an early
  mask on her arm instead of the bag.

### `removal_diagnose.py` — why did a removal leave the object?

```
venv\Scripts\python.exe scripts\removal_diagnose.py photo.jpg --mask mask.png --result out.png --grow 40
```

Five stages, cheapest first, stopping at the one that answers it. Prints the measured facts table up
front so the failure mode is known before you start. See `docs/OBJECT_REMOVAL.md`.

## Slow tools — load a model, seconds to minutes

### `diagnostics.py`

```
venv\Scripts\python.exe scripts\diagnostics.py photo.jpg --mask mask.png --leak  --result out.png
venv\Scripts\python.exe scripts\diagnostics.py photo.jpg --mask mask.png --prompt
venv\Scripts\python.exe scripts\diagnostics.py photo.jpg --mask mask.png --engine
```

- `--leak` distinguishes "the model returned the original" from "the composite chose it" — identical
  in the output, opposite meanings. Also attributes reverted pixels to `PROTECT` labels, which is how
  you find that a strap running through hair can never be removed.
- `--prompt` A/B on the same crop, one model load. **Measured answer here: no.** All four prompts on
  a thin mask gave 0.0%, including one that reliably works on a thick mask. Re-run to confirm on new
  photos, not because it is expected to help.
- `--engine` both engines, side by side. FLUX is the default and the better of the two.

## Regression suites

```powershell
python scripts/test_image_api.py
python scripts/test_remove_api.py
python scripts/test_sam_mask.py
python scripts/test_body_metrics.py --no-sapiens
python scripts/test_body_dataset.py
python scripts/test_inspection.py
```

Run from the repository root after [installing the image dependencies](USAGE.md#image-studio-web-ui).
The SAM suite skips model calls unless both `checkpoints/sam2.1-large/` and
`temp/probes/sammask/photo.png` are present. Real-photo measurement checks
also require local analysis fixtures. Read the skip messages when evaluating
coverage.

## Where the artefacts live

| path | what |
|---|---|
| `outputs/diagnose/` | mask-over-grid overlays and grown masks, regenerated on demand |
| `outputs/masks/` | the masks worth keeping: `bag_box_union_mask.png`, `bag_box_union_grown40.png` |
| `outputs/removed/` | `bag_grown40_seed1446785920.png` — the best result on the beach photo |
| `temp/probe/` | sheets from `probe_kit.py` |
| `temp/verify/` | sheets from `verify_edit.py` |
| `temp/diagnostics/` | the `--engine` and `--leak` figures |
| `temp/probes/evidence/` | 11 historical visual checks, with a README mapping each to its finding |
| `temp/probes/*.py` | three one-offs kept because they watch for the `outputs/` deletion: `canary.py`, `watch_outputs.py`, `handle_check.py` |

`temp/` is gitignored, so the figures stay local and the sources stay in `scripts/`.

## Still open

`outputs/` was emptied twice in one session by something outside the repo. Cause unknown. The three
probes above are the watching tools; there is no fix, only detection.
