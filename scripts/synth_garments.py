"""Generate synthetic garment photos whose CLASS LABEL IS KNOWN BY CONSTRUCTION.

Why this is not the pseudo-labelling that already failed
-------------------------------------------------------
Pseudo-labelling fed the model its own predictions back as training data, so a wrong name reproduced
itself - confirmation bias with extra steps. It was rejected on that basis and that rejection stands.

This is different in one specific way: **the label comes from the prompt, not from a model.** A prompt
reading "a woman wearing a red pleated skirt" states the class; the class is authored, not inferred.
The mask can still come from a proposal, and it will sometimes be wrong - but the *name* is ground
truth, and the name is what this project cannot get any other way.

That matters because the measured bottleneck is subject count. Three wardrobes gave three women, and
LOSO showed cross-subject garment naming sits at 0.24-0.88 depending on who is being tested. Generated
subjects add variation the real data does not have.

What this does NOT claim
------------------------
Generated skin, fabric and sensor noise do not match real camera output. Training on these shifts the
input distribution. So they are meant to be MIXED with real photos, never to replace them, and the
real held-out subject must stay the test set or the measurement stops meaning anything. Whether they
help at all is an experiment, not an assumption - see `synth_experiment` usage in docs.

What is deliberately varied
---------------------------
Skin tone, body shape, age range, setting and lighting, because three wardrobes of one region are the
reason the model does not generalise. Six per class, weighted toward SKIRT and PANTS, which are the two
classes stuck at noise level (+0.012 and +0.017 over stock).

Usage:
    venv\\Scripts\\python.exe scripts\\synth_garments.py --per-class 6
    venv\\Scripts\\python.exe scripts\\synth_garments.py --per-class 1 --out outputs/synth_test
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

FLUX = ROOT / "checkpoints" / "flux2-klein-4b"
CLASSES = ("upper_clothes", "dress", "skirt", "pants")

# The garment phrase is the only part that determines the label. Everything else exists to vary the
# person and the setting, which is the thing the real data failed to vary.
SUBJECTS = [
    "a tall woman in her thirties with dark brown skin",
    "a young woman with light olive skin and curly black hair",
    "a woman in her fifties with fair skin and short grey hair",
    "a plus-size woman with medium brown skin",
    "a slim woman with very fair skin and straight blonde hair",
    "a woman with deep brown skin and long braided hair",
]
SETTING = [
    # Bright and varied. The first run used "warm evening light against a dark background" and three
    # of four images came back near-black under dramatic side light, while the real wardrobe photos
    # are bright and evenly lit. Training on that pairing would teach the model a lighting prior it
    # will never meet in production, and it is a domain gap on top of the resolution gap.
    "standing outdoors on a city street in bright daylight",
    "standing in a plain studio against a light grey wall under even lighting",
    "seated on a wooden bench in a sunny park",
    "standing on a sandy beach under bright overcast light",
    "standing indoors near a large window in soft even daylight",
    "standing outside a building on a sunny afternoon",
]
FRAMING = [
    "full body photo, head to toe visible",
    "full body photo, whole body visible",
    "three quarter body photo, knees and feet visible",
    "full body photo, feet on the ground visible",
    "full body photo, entire figure in frame",
    "full body photo, head to ankles visible",
]
GARMENT = {
    "upper_clothes": [
        "wearing a plain fitted cotton t-shirt",
        "wearing a button-down denim shirt",
        "wearing a cream knitted sweater",
        "wearing a sleeveless striped blouse",
        "wearing a black hooded sweatshirt",
        "wearing a short sleeved polo shirt",
    ],
    "dress": [
        "wearing a plain black sleeveless midi dress",
        "wearing a long floral maxi dress",
        "wearing a fitted red bodycon dress",
        "wearing a cream cotton shirt dress",
        "wearing a plain white slip dress",
        "wearing a dark green ankle length dress",
    ],
    # "only a skirt" on purpose: the real wardrobes rarely show a skirt without a top, so the model
    # has almost never seen a garment that is nothing but a skirt.
    "skirt": [
        "wearing only a plain black knee length skirt, bare midriff and bare legs",
        "wearing only a red pleated midi skirt, bare midriff and bare legs",
        "wearing only a cream linen maxi skirt, bare midriff and bare legs",
        "wearing only a blue denim mini skirt, bare midriff and bare legs",
        "wearing only a grey wool skirt to the knees, bare midriff and bare legs",
        "wearing only a yellow flowy midi skirt, bare midriff and bare legs",
    ],
    "pants": [
        "wearing only a pair of plain black trousers, bare midriff and bare feet",
        "wearing only blue jeans, bare midriff and bare feet",
        "wearing only grey sweatpants, bare midriff and bare feet",
        "wearing only beige chino trousers, bare midriff and bare feet",
        "wearing only dark denim straight leg jeans, bare midriff and bare feet",
        "wearing only white wide leg cotton trousers, bare midriff and bare feet",
    ],
}
STYLE = "photorealistic photograph, natural lighting, sharp focus, no text, no watermark"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--per-class", type=int, default=6)
    ap.add_argument("--per-pants", type=int, default=None,
                    help="override the count for pants/skirt; defaults to --per-class")
    ap.add_argument("--out", type=Path, default=ROOT / "outputs" / "synth")
    ap.add_argument("--steps", type=int, default=4)
    ap.add_argument("--size", type=int, default=768)
    ap.add_argument("--seed", type=int, default=20261007)
    ap.add_argument("--sheet-cell", type=int, default=260)
    a = ap.parse_args()

    import torch

    if not (FLUX / "model_index.json").is_file():
        raise SystemExit(f"no FLUX pipeline at {FLUX}")
    if not torch.cuda.is_available():
        raise SystemExit("no CUDA device")

    from diffusers import Flux2KleinPipeline
    from PIL import Image, ImageDraw

    jobs: list[tuple[str, str, str]] = []
    # ONE running index across all classes. The first version indexed subjects per class, so a run of
    # `--per-class 1` produced four images of the SAME woman in four near-identical dark studios - the
    # opposite of the variety this is meant to add. Every attribute now advances with the global
    # counter, so any run of at least len(SUBJECTS) images varies the person.
    gi = 0
    for cls in CLASSES:
        n = a.per_class if cls not in ("pants", "skirt") else (a.per_pants or a.per_class)
        for _ in range(n):
            subject = SUBJECTS[gi % len(SUBJECTS)]
            setting = SETTING[gi % len(SETTING)]
            framing = FRAMING[gi % len(FRAMING)]
            garment = GARMENT[cls][gi % len(GARMENT[cls])]
            prompt = f"{framing} of {subject}, {setting}, {garment}. {STYLE}"
            jobs.append((cls, prompt, garment))
            gi += 1

    print(f"{len(jobs)} images -> {a.out}")
    print(f"FLUX {FLUX.name}, {a.steps} steps, {a.size}px, seed {a.seed}")
    print("label source = the prompt, NOT a model. that is the whole point.\n")
    print("progress -> outputs/progress/runs.jsonl\n")

    # This checkpoint is Flux2KleinPipeline, a DISTILLED variant with a Qwen3 text encoder and a single
    # tokenizer. Loading it as the standard FluxPipeline asks for text_encoder_2 and raises a list of
    # missing components, which reads like a broken download rather than the wrong class.
    pipe = Flux2KleinPipeline.from_pretrained(str(FLUX), torch_dtype=torch.bfloat16).to("cuda")
    pipe.set_progress_bar_config(disable=True)

    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / "images").mkdir(exist_ok=True)
    rows: list[dict] = []
    t0 = time.time()
    w = a.size
    # Portrait for full-body garments, rounded to a multiple of 16. The first run used
    # int(size * 1.35) = 691, and the pipeline warned it was resizing anyway because neither
    # dimension was divisible by 16 - so the saved image was not the size that was asked for.
    h = max(16, round(a.size * 1.35 / 16) * 16)

    with progress("synth", total=len(jobs), per_class=a.per_class, steps=a.steps) as bar:
        for i, (cls, prompt, garment) in enumerate(jobs):
            seed = a.seed + i
            g = torch.Generator("cuda").manual_seed(seed)
            img = pipe(prompt=prompt, num_inference_steps=a.steps,
                       height=h, width=w, generator=g).images[0]
            name = f"{cls}_{i:03d}.png"
            img.save(a.out / "images" / name)
            rows.append({"file": name, "label_class": cls, "label_source": "prompt",
                         "prompt": prompt, "garment_phrase": garment,
                         "seed": seed, "size": [w, h], "steps": a.steps,
                         "status": "generated_unverified",
                         "note": "class is authored in the prompt; the mask is NOT yet verified"})
            bar.tick(f"{name}  {cls}")
        bar.finish()

    (a.out / "prompts.jsonl").write_text(
        "".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")

    # contact sheet
    cols = 6
    cell = a.sheet_cell
    ch = int(cell * h / w)
    rown = (len(rows) + cols - 1) // cols
    sheet = Image.new("RGB", (cols * cell, rown * (ch + 18) + 26), (250, 249, 246))
    d = ImageDraw.Draw(sheet)
    d.text((5, 6), "SYNTHETIC GARMENTS - the CLASS comes from the prompt, not from a model.  "
                   "These are candidates for training data, NOT verified labels yet.",
           fill=(20, 20, 24))
    for i, r in enumerate(rows):
        im = Image.open(a.out / "images" / r["file"]).resize((cell - 4, ch - 4), Image.LANCZOS)
        x, y = (i % cols) * cell, (i // cols) * (ch + 18) + 24
        sheet.paste(im, (x + 2, y))
        d.text((x + 3, y - 11), r["label_class"][:14], fill=(50, 50, 56))
    sp = a.out / "synth_sheet.png"
    sheet.save(sp)

    dt = time.time() - t0
    print(f"\ngenerated {len(rows)} images in {dt / 60:.1f} min ({dt / max(1, len(rows)):.1f}s each)")
    from collections import Counter

    c = Counter(r["label_class"] for r in rows)
    print("\n  class            images")
    for k in CLASSES:
        print(f"  {k:<16}{c.get(k, 0):>6}")
    print(f"\nwrote {a.out / 'prompts.jsonl'}")
    print(f"wrote {sp}  {sheet.size[0]}x{sheet.size[1]}")
    print("\nThese have a KNOWN CLASS but NO VERIFIED MASK. Before any of this becomes training")
    print("data the masks have to be proposed and checked, exactly like the prefill queue.")
    return 0


if __name__ == "__main__":
    sys.exit(main())