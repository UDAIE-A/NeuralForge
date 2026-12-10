# VisionForge — garment vision model

> **Two models live in this repository. They are unrelated.**
>
> | | |
> |---|---|
> | **NeuralForge** | `neuralforge/` — decoder-only transformer language model trained from scratch in PyTorch. Parameter counts vary by preset and vocabulary size. |
> | **VisionForge** | `visionforge/` — SegFormer-B2 semantic segmentation, **27,362,003 parameters**, 18 classes. Reads **images**, assigns a class to every pixel. This document. |

A change to one never requires a change to the other.

## The one-line summary

VisionForge finds garments well and names them poorly, and the naming is limited by **how many
people** the training data contains, not by epochs, architecture, or label volume.

## Identity

```
visionforge/config.py is the single source of truth for the class map.
```

The garment ids were previously copied into a dozen scripts. Those ids are baked into every saved
label map, every annotation file and every metric, so a divergence between two copies would be a
silent correctness bug rather than a style complaint. Import `GARMENT_ID` from `visionforge.config`
instead of redeclaring it; `describe()` prints a header, and `best_checkpoint()` deliberately returns
the **stock** checkpoint — each `segformer-holdout_*` model is missing one subject, so none of them
is honestly described as covering the data.

Licences: SegFormer Apache-2.0, SAM 2.1 Apache-2.0, **Sapiens CC-BY-NC-4.0 — non-commercial only.**

## Pipeline

To open the local garment annotation editor, first install the
[image dependencies and weights](USAGE.md#image-studio-web-ui). Supply your own
folder of source photos.

```powershell
python -m visionforge
python scripts/annotate_garments.py --photos data/photos
python scripts/annotate_garments.py --serve
```

Open [the annotation editor](http://127.0.0.1:8765/annotate.html). By default it saves to
`outputs/annotations/`. Review the labels and source coverage before building
a dataset for fine-tuning. The pipeline below describes the separate
label-sheet workflow for prefilled masks.

```
photos ──► prefill_annotations.py ──► label sheet ──► make_label_sheet.py
           (model proposes the MASK,           (a person names the CLASS)
            gated: size, person overlap,
            head cut, cloth overlap, flip TTA)
                    │
                    ▼
           apply_label_answers.py ──► reviewed.jsonl
                    │
                    ▼
           build_mixed_dataset.py ──► dataset.json + split.json + report.json
                    │
                    ▼
           finetune_segformer.py ──► checkpoint    loso_segformer.py ──► 3-fold estimate
```

The division of labour is deliberate and is the whole reason this is tractable:

* **the mask comes from the model** — it locates garments at IoU 0.910 against human labels, so
  asking a person to draw outlines would waste the part that is already solved;
* **the class comes from a person looking at the photo** — because there is no automatic source that
  works. See "What was tried and rejected" below.

## What was tried and rejected, with the measurements

| attempt | result | why it fails |
|---|---|---|
| stock `segformer_b2_clothes` | unusable on this wardrobe | garment labels on walls, faces, beaches |
| SAM + CLIP | failed | low-confidence mislabels, no usable confidence separation |
| pseudo-labelling with our own model | rejected | the model names its own regions, so errors reproduce — confirmation bias |
| class from Sapiens geometry (`garment_geometry.py`) | rejected | `Lower_Clothing` absent on 8 of 8 sampled photos; `Upper_Clothing` swallows whole saris |
| `on_person` as the cloth test | replaced | measures the whole *body*, and Sapiens calls blankets and floor `Torso`; photo_0005 passed at 0.72 while 43% of the region was background |

`garment_geometry.py` is kept in the repo specifically because a rejected idea with its measurement
attached is worth more than a deleted script.

## The gate that made the labelling work

Comparing the strict pool (flip-agreement ≥ 0.90) with the loose pool (≥ 0.70):

```
strict pool: 95-96% agreement with the model's name
loose  pool:    82% agreement, 7 real corrections
```

Reviewing only confident regions teaches almost nothing — the gate has already discarded every hard
case. The signal is entirely in what the gate rejected. Lower the threshold to widen the review pool.

`--only skirt,pants` exists because the coverage gate needs 3 **photos** per class and `pants` is the
binding constraint; reviewing at random spends most sheets on `dress`, which is not short.

## Two classes of bug that both produced plausible numbers

These are recorded because each one made a result look better than it was, and neither raised.

**1. Split keyed by photo file name.** Subjects 1 and 3 both contain `photo_0009.jpg`. Keying rows
and label maps by bare name collapsed 121 rows into 97 maps, each collision overwriting the other,
and put 16 photo names in both train and test. A cross-subject measurement was partly scoring a photo
against another woman's label map. Fixed by a store-qualified row `id`; `build_mixed_dataset.py` now
refuses to write a split whose ids overlap or whose label paths collide.

**2. The final metric read the last epoch, not the best checkpoint.** With early stopping, the last
epoch is not the saved model. One run reported 0.4351 for a checkpoint that actually scores 0.3964 —
flattering by 0.04. `finetune_segformer.py` now reloads `<out>/best` before the final evaluation.

Also fixed: `--eval-only` crashed before writing its report, on the run whose output mattered most.

## How to read the metrics

* **TEST is the only number worth quoting.** It is measured on a subject held out of training.
* **VAL is not evidence.** It is measured on the same people as TRAIN. On this project VAL has
  repeatedly read 0.25–0.38 higher than TEST.
* **Pixel accuracy is meaningless here** — background dominates, so a model that says `dress`
  everywhere scores well and is useless.
* **Compare only within one split.** Two earlier measurements disagreed (+0.040 and +0.022) purely
  because the val partition differed.

## Known limitations, stated plainly

* **Three subjects.** This is the binding constraint on naming. `skirt` reaches ~0.69 on the people it
  trained on and ~0.32 on a new one: it learns the class *for those women*, not the class.
* **A sari is labelled `dress`.** Roughly half this wardrobe is saris, so a large share of the label
  mass rests on a documented-but-arbitrary convention. A fifth class for draped garments is the
  obvious next change to the label map.
* **Region grouping was lost once.** `test_annotate_ui.py` blanked every row's labels on exit,
  destroying 209 human regions. Recovered pixel-exactly from the surviving label maps
  (`rebuild_annotations.py`, verified by repaint) but regrouped 209 regions into 89. Photos and
  classes are exact; region-level counts are not comparable to before.
* **Any test must snapshot, never clean up by inference.** Two separate test scripts in this project
  destroyed data by assuming they knew which state they owned.
