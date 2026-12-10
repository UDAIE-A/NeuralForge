# NeuralForge Usage Guide

Train and evaluate a text checkpoint, work with images in Studio, or look up
the CLI options for each workflow.

- [Setup](#setup)
- [Quick start](#quick-start)
- [Training (`train.py`)](#training-trainpy)
  - [Arguments](#train-arguments)
  - [Examples](#train-examples)
- [Generation (`generate.py`)](#generation-generatepy)
  - [Arguments](#generate-arguments)
  - [Examples](#generate-examples)
  - [Precision and VRAM](#precision-and-vram)
- [Model presets](#model-presets)
- [Choosing a tokenizer](#choosing-a-tokenizer)
- [BitNet ternary weights](#bitnet-ternary-weights) — ternary `{-1,0,+1}` weights; **does not cut VRAM**
- [Sampling guide](#sampling-guide)
- [Preparing the corpus](#preparing-the-corpus-and-why)
- [Evaluating a checkpoint](#evaluating-a-checkpoint-scriptseval_modelpy)
- [Live and offline teaching](#live-and-offline-teaching)
- [Recommended settings for a 12 GB GPU (RTX 3060)](#recommended-settings-for-a-12-gb-gpu-rtx-3060)
- [Checkpoints](#checkpoints)
- [Best-use-case recipes](#best-use-case-recipes)
- [Image Studio](#image-studio-web-ui)
- [Windows training monitor](#windows-training-monitor)
- [Troubleshooting](#troubleshooting)

---

## Setup

```powershell
git clone https://github.com/UDAIE-A/NeuralForge.git
cd NeuralForge
python -m venv venv
.\venv\Scripts\Activate.ps1
python -m pip install torch --index-url https://download.pytorch.org/whl/cu126
python -m pip install -r requirements.txt
python -c "import torch; print(torch.cuda.is_available())"
```

Run from the repository root. The quick start was tested with Python 3.12
and CUDA-enabled PyTorch. Training and text generation require an NVIDIA GPU
with CUDA. On Linux, activate the environment with `source venv/bin/activate`.

---

## Quick start

Save a few pages of UTF-8 text as `data/train.txt`. This smoke run checks that
training can publish a checkpoint and generation can load it.

```powershell
python train.py --preset tiny --name first-run --data data/train.txt --char --seq-len 128 --batch-size 8 --max-steps 20 --no-compile
python generate.py --checkpoint checkpoints/first-run.pt --prompt "Once upon a time" --max-tokens 30
```

---

## Training (`train.py`)

```bash
python train.py --data <file> [options]
```

### Train arguments

| Argument | Type | Default | Description |
|----------|------|---------|-------------|
| `--config` | path | `None` | JSON file of run settings (see `configs/`). Any key matching a flag below; an explicit flag still wins. |
| `--data` | paths/text | **required** | One or more training inputs. May be supplied via `--config` instead. |
| `--preset` | choice | `tiny` | Model size: `tiny`, `small`, `base`, `large`, `xl`, `xxl`. |
| `--val-data` | paths/text | `None` | One or more validation inputs. Without them, the trainer holds out the last `--val-fraction` of the training text. |
| `--epochs` | int | `10` | Number of passes over the data. |
| `--vocab-size` | int | `8000` | Target vocab for the **BPE** tokenizer (ignored with `--char`). |
| `--seq-len` | int | `512` | Context length (tokens per training sequence). |
| `--batch-size` | int | `32` | Sequences per step. Lower this first if you run out of VRAM. |
| `--lr` | float | `3e-4` | Peak learning rate (cosine decay with warmup). |
| `--checkpoint-dir` | path | `checkpoints` | Where checkpoints and the tokenizer are saved. |
| `--resume` | path | `None` | Resume training from a checkpoint `.pt`. |
| `--char` | flag | off | Use the instant character-level tokenizer instead of BPE. |
| `--name` | str | `<preset>` | Base model name. While training: `<name>_train.pt` and `<name>_best.pt`; a finished run leaves only `<name>.pt`. |
| `--keep-best` | flag | off | Keep `<name>_best.pt` after publishing (it duplicates the weights in `<name>.pt`). |
| `--grad-accum` | int | `1` | Gradient accumulation steps — simulates a larger batch without more VRAM. |
| `--num-workers` | int | platform | DataLoader workers (`0` on Windows, `8` elsewhere). |
| `--warmup-steps` | int | adaptive | LR warmup steps (default: capped at ~10% of the run). |
| `--stride` | int | `seq_len` | Sliding-window stride between training sequences. The default gives **non-overlapping** windows, so each token is seen once per epoch. A smaller stride shows every token multiple times and accelerates memorization. |
| `--dropout` | float | preset (`0.1`) | Dropout probability. Raise it when validation loss stalls above training loss. |
| `--early-stopping` | int | off | Stop after N consecutive evaluations with no validation improvement. |
| `--val-fraction` | float | `0.05` | Fraction of the corpus held out for validation when `--val-data` is not given. |
| `--max-steps` | int | `None` | Hard cap on optimizer steps regardless of `--epochs`, so a run can be sized in tokens rather than passes. |
| `--quantize` | flag | off | BitNet b1.58 ternary weights in the transformer blocks. **Does not reduce VRAM** (see [BitNet ternary weights](#bitnet-ternary-weights)). Must be trained from scratch. |
| `--bf16` | flag | off | Use BF16 autocast on a GPU with BF16 support. |
| `--grad-checkpoint` | flag | off | Recompute activations during backpropagation to reduce memory use. |
| `--experts` | int | `0` | Number of experts per feed-forward layer. Zero selects the dense feed-forward layer. |
| `--experts-per-tok` | int | `2` | Number of experts selected per token when MoE is enabled. |
| `--d-model`, `--n-heads`, `--n-layers`, `--d-ff` | int | preset | Override individual preset dimensions to define a custom model size. |
| `--no-compile` | flag | off | Disable `torch.compile` (auto-skipped if Triton is missing). |
| `--seed` | int | `None` | Random seed for reproducible runs (torch/cuda/python/numpy). |
| `--save-interval` | int | adaptive | Checkpoint save interval in optimizer steps (default: ~30 saves per run, so 300 steps = every 10, 3000 = every 100). |

**Set in code (not CLI flags)** — defaults in `neuralforge/training/trainer.py`:
`compile_model=True` (torch.compile), `eval_interval=500`.
The LR warmup is adaptive: with no `--warmup-steps`, it's capped at ~10% of
the run so short training sessions still reach the full LR and cosine decay.
Checkpoint saves are also adaptive: without `--save-interval`, the rolling
`<name>_train.pt` is written ~30 times per run (300 steps → every 10, 3000 →
every 100).

### Train examples

```bash
# Fast experiment — char tokenizer, single book
python train.py --preset small --data data/dracula.txt --char --epochs 50 --seq-len 256 --batch-size 24

# Serious run — BPE tokenizer on the big combined corpus
python train.py --preset small --data data/train_large.txt --vocab-size 8000 --epochs 20 --seq-len 384 --batch-size 12

# Explicit validation file
python train.py --preset small --data data/train.txt --val-data data/sample.txt --char --epochs 30

# Resume an interrupted run
python train.py --preset small --data data/train_large.txt --char --epochs 20 --resume checkpoints/small_train.pt

# Custom checkpoint directory and learning rate
python train.py --preset tiny --data data/alice.txt --char --epochs 100 --lr 5e-4 --checkpoint-dir runs/alice_tiny
```

During training you get a live dashboard: epoch/batch progress, loss + trend
sparkline, GPU utilization/memory/temperature, tokens/sec, and ETA. Press
`Ctrl+C` to save `<name>_train.pt` and print a resume command.

---

## Generation (`generate.py`)

```bash
python generate.py --checkpoint <file> [options]
```

### Generate arguments

| Argument | Type | Default | Description |
|----------|------|---------|-------------|
| `--checkpoint` | path | **required** | Model checkpoint `.pt` to load. |
| `--tokenizer` | path | auto | Override tokenizer selection. By default, generation prefers the embedded tokenizer and falls back to `tokenizer.pkl` beside the checkpoint. |
| `--prompt` | str | `"The "` | Starting text. |
| `--max-tokens` | int | `200` | Number of new tokens to generate. |
| `--temperature` | float | `0.8` | Randomness. Lower = focused, higher = creative. |
| `--top-k` | int | `50` | Sample only from the k most likely tokens. |
| `--top-p` | float | `None` | Nucleus sampling: keep the smallest set of tokens with cumulative probability ≥ p (e.g. `0.9`). |
| `--repetition-penalty` | float | `1.0` | `>1.0` discourages repeating tokens already generated (try `1.1`–`1.3`). |
| `--interactive` | flag | off | Prompt-response loop; type `quit` to exit. |
| `--seed` | int | `None` | Random seed for reproducible generation. |
| `--dtype` | str | `fp16` | Weight/activation precision: `fp16`, `bf16`, `fp32`, or `auto` (keep the checkpoint's own). See [Precision and VRAM](#precision-and-vram). |
| `--kv-dtype` | choice | `auto` | KV storage format. Choose `auto`, `fp32`, `fp16`, `bf16`, or per-head `int8`. |
| `--kv-offload` | flag | off | Store the KV cache in pinned system RAM and transfer it as needed. |
| `--offload` | flag | off | Enable CPU/GPU offloading for transformer blocks and experts. |
| `--speculative` | flag | off | Enable exact prompt-lookup speculative decoding for greedy generation (`--temperature 0`). |
| `--stop-at-newline` | flag | off | Trim a decoded answer at a blank-line turn boundary when the tokenizer preserves it. |

### Precision and VRAM

In one greedy generation benchmark on `medium186_v1.pt`, peak VRAM fell from
about 790 MB in FP32 to 390 MB in FP16 or BF16. Both reduced-precision runs
produced byte-identical text to the FP32 run in that benchmark.

| `--dtype` | 186M model, peak VRAM | notes |
|---|---|---|
| `fp32` | ~790 MB | same as the checkpoint; useful as a reference |
| `fp16` | ~390 MB | Default with more significand precision than BF16 |
| `bf16` | ~390 MB | Same storage size with a wider exponent range |
| `auto` | varies | Use the loader's default weight precision |

Two notes:

- Decode was about 8% slower in that benchmark. Measure your own checkpoint and
  context length when choosing a precision.
- Training keeps FP32 master weights and uses autocast for compute.

The KV cache grows with context length and batch size. At batch size one, the
prefill and decode cache for a full 4,096-token `xxl` context contains roughly
10 GiB of FP32 data or 5 GiB of FP16 data before allocator overhead. The default
`--kv-dtype auto` follows the activation precision. `--kv-dtype int8` stores
the cache at lower precision. CPU offload reduces GPU residency and adds
transfers during generation.

The web UI applies the same default (chat runs fp16); live teaching stays fp32
because it takes optimizer steps.

### Generate examples

```bash
# Basic
python generate.py --checkpoint checkpoints/small.pt --prompt "It was " --max-tokens 200

# Higher-quality sampling (recommended): nucleus + repetition penalty
python generate.py --checkpoint checkpoints/small.pt --prompt "It was " \
    --max-tokens 300 --temperature 0.8 --top-p 0.9 --repetition-penalty 1.2

# More deterministic / focused
python generate.py --checkpoint checkpoints/small.pt --prompt "Chapter 1 " \
    --temperature 0.5 --top-k 20

# Interactive chat-style loop
python generate.py --checkpoint checkpoints/small.pt --interactive --top-p 0.9 --repetition-penalty 1.2

# Point at a specific tokenizer
python generate.py --checkpoint runs/alice_tiny/tiny.pt --tokenizer runs/alice_tiny/tokenizer.pkl --prompt "Alice "
```

---

## Model presets

Parameter counts use each preset's default vocab; the embedding scales with
the actual tokenizer vocab at train time.

| Preset | Params | d_model | n_heads | n_layers | d_ff |
|--------|--------|---------|---------|----------|------|
| `tiny` | ~2M | 128 | 4 | 4 | 512 |
| `small` | ~12M | 256 | 8 | 8 | 1024 |
| `base` | ~138M | 768 | 12 | 12 | 3072 |
| `large` | ~435M | 1024 | 16 | 24 | 4096 |
| `xl` | ~2.2B | 2048 | 32 | 32 | 8192 |
| `xxl` | ~22B | 4096 | 32 | 80 | 16384 |

The training CLI uses a single CUDA device. Peak training memory depends on
vocabulary size, batch size, sequence length, optimizer state, and activation
checkpointing. See the measured RTX 3060 example below.

---

## Choosing a tokenizer

| | Character (`--char`) | BPE (default) |
|---|---|---|
| Tokenizer training | Instant | Fast (heap-based merge learning) |
| Output quality | Lower | Higher |
| Best for | Quick experiments, tiny data | Serious runs, larger corpora |
| Vocab control | Fixed (unique chars) | `--vocab-size` (e.g. 8000) |

Rule of thumb: prototype with `--char`, train your keeper model with BPE.

---

## BitNet ternary weights

`train.py --quantize` trains the transformer projections with ternary
`{-1, 0, +1}` weights (BitNet b1.58, W1.58).

**It does not reduce VRAM.** The master weights are still stored fp32 and the GEMM
still runs fp32, so ternary inference is currently *larger* and ~2.3× slower than
plain fp32. Use `--dtype fp16` for memory (see [Precision and VRAM](#precision-and-vram)).

Must be trained from scratch — an existing fp32 checkpoint cannot be converted,
which is the whole point of the straight-through estimator.

```bash
python train.py --preset tiny --quantize --data data/train.txt --epochs 20
python scripts/bitnet_scale_test.py     # matched dense-vs-ternary grid
```

The grid trains 12 runs (2 model sizes × 3 data levels × dense/ternary) with an
identical step budget, batch size, LR and seed in every run. Corpora are
prefix-truncations of one file, so content is constant and only quantity varies.
It prints the held-out loss gap per cell and writes
`runs/bitnet_scale/results.json`.

```bash
python scripts/bitnet_scale_test.py --steps 1500    # quicker
python scripts/bitnet_scale_test.py --only tiny     # one model size
```

Treat the gap with care: a single seed at these sizes cannot resolve differences
below roughly 1–2%, so a gap that changes sign between neighbouring cells is
noise. Full details, measured numbers, and what is / isn't implemented:
[docs/BITNET.md](BITNET.md).

---

## Sampling guide

- **temperature** — scales randomness. `0.5` = safe/repetitive, `0.8` = balanced, `1.0+` = adventurous.
- **top-k** — hard cap on candidate tokens. Small (10–20) = focused, large (50+) = diverse.
- **top-p** (nucleus) — adaptive alternative to top-k; `0.9`–`0.95` is a good range. You can combine with top-k or pass `--top-k 0`-style by leaving top-k and relying on top-p.
- **repetition-penalty** — `1.0` off; `1.1`–`1.3` curbs loops (very helpful for small models).

Good default for readable output:
`--temperature 0.8 --top-p 0.9 --repetition-penalty 1.2`.

---

## Preparing the corpus, and why

`train.py` splits the corpus at a character offset when `--val-data` is not given.
Repeated documents can land on both sides of that split. These historical
measurements used local corpora under `data/`.

| corpus | size | duplicate docs | val lines also in train |
|---|---|---|---|
| `pretrain_100mb.txt` | 103 MB | 63.3% | **100%** |
| `combined_conv.txt` | 25 MB | 64.5% | 96.5% |
| `training_40mb.txt` | 37 MB | 23.4% | 19.1% |

In the `pretrain_100mb.txt` measurement, all sampled validation 12-grams also
appeared in training. A validation loss of 0.77 (perplexity 2.17) on that split
gave little evidence about performance on unseen text.

Use `scripts/prepare_corpus.py` to build a deduplicated split and measure
remaining overlap. Supply your own input corpus.

```powershell
# report only, write nothing
python scripts/prepare_corpus.py --input data/corpus.txt --dry-run

# writes data/prepared/{train,val}.txt + report.json
python scripts/prepare_corpus.py --input data/corpus.txt --out-dir data/prepared --val-fraction 0.02

# train on both halves explicitly
python train.py --config configs/retrain_v2.json --data data/prepared/train.txt --val-data data/prepared/val.txt
```

It removes exact duplicates (on a whitespace-normalized key, so reformatting does
not defeat it), near-duplicates (word-shingle containment), and repeated boilerplate
templates. It assigns whole documents to each half and checks for exact
duplicates and sampled 12-gram overlap across the split. Check for a passing
report before using the output. The script exits with status 2 if the split
fails its checks.

Measured on `pretrain_100mb.txt`: exact duplicates 116,081, near duplicates 977,
boilerplate 63, leaving 68,046 documents / 40.8 MB behind 103 MB of file. Shared
validation 12-gram ratio 0.0017 — clean. Near-duplicate removal uses a shingle
inverted index rather than comparing all pairs, so it finishes in minutes, not hours.

---

## Evaluating a checkpoint (`scripts/eval_model.py`)

```bash
python scripts/eval_model.py --checkpoint checkpoints/medium186_v2.pt
python scripts/eval_model.py --checkpoint <path> --json     # machine-readable
```

The evaluator reports five groups alongside any held-out loss you measured
during training.

1. **in-context learning** — measures whether the checkpoint follows a QA
   pattern shown in the prompt and answers an unseen question.
2. **tokenizer health** — does a newline survive a round-trip at all?
3. **factual recall** — teacher-forced, so it scores knowledge rather than the luck
   of a sampled continuation.
4. **chat behaviour** — does it answer, stop, stay on one turn.
5. **raw continuation** — fluency and degeneration, independent of chat formatting.

Historical result from a local checkpoint:

```
medium186_v1.pt   tokenizer v1 (newlines lost) | in-context FAIL | facts 0/6
```

`scripts/verify_changes.py` checks whether an eligible local checkpoint
preserves newlines and whether the evaluator reports its in-context score.
A v2 tokenizer preserves the turn separators. Use a fresh capability run to
measure whether retraining also improved the model's answers.

---

## Live and offline teaching

```powershell
python learn.py --checkpoint checkpoints/small.pt --interactive
python scripts/teach_domain.py --checkpoint checkpoints/small.pt --skill data/skills/country_capital.json --replay data/chat_corpus.txt
python scripts/lora_finetune_v2.py --base-model checkpoints/small.pt --data data/chat_corpus.txt --rank 32 --steps 2000
```

Use a local text checkpoint and supply a chat corpus with `User:` and
`Assistant:` turns for the replay and offline tuning examples. Live teaching
accepts `y` to approve, `n` to reject, a replacement answer to teach, or `s` to
skip. It records feedback in `checkpoints/feedback.jsonl` by default. Pass
`--export data/learned_interactions.txt` to export an offline corpus. Text
Studio also exposes feedback controls and a Live Learning card.

`teach_domain.py` trains LoRA on a deterministic lesson split and reports
scores for taught and held-out examples. `teach_eval.py` probes retention and
generation. On the earlier 186M checkpoint, one teaching run mastered the
taught facts while scoring 0/6 on held-out facts. Evaluate both sets when you
change the base model, lessons, or replay corpus.

Use conversation turns for replay when you want to preserve chat behavior.
The historical replay test reported +0.65 chat drift with prose and +0.04 with
conversation replay on the same configuration. `scripts/teach_safe_demo.py`
compares sequential teaching with joint teaching, replay, and LoRA. Offline
instruction tuning supervises each assistant turn and skips windows that contain
no assistant tokens.

---

## Recommended settings for a 12 GB GPU (RTX 3060)

`small` is the sweet spot. Start conservative, then raise `--batch-size`
until you're near ~11 GB (watch the dashboard's GPU memory), then back off.

**Do not raise `--batch-size` past that point on this GPU.** Measured on the 186M
config (d_model 864, 15 layers, seq_len 512):

| batch | grad-accum | tokens/step | throughput | peak VRAM |
|---|---|---|---|---|
| 4 | 4 | 8,192 | **5,091 tok/s** | 7.1 GB |
| 8 | 2 | 8,192 | 202 tok/s | 11.6 GB |

Same effective batch, 25× slower. At 11.6 of 12 GB the allocator has no headroom
and every step is spent in allocation pressure rather than compute. Batch 4 leaves
5 GB spare, which is what you want for a multi-day run.

```bash
# Recommended keeper run (BPE) on the big corpus
python train.py --preset small --data data/train_large.txt \
    --vocab-size 8000 --epochs 20 --seq-len 384 --batch-size 12

# Fast iteration (char)
python train.py --preset small --data data/train_large.txt \
    --char --epochs 15 --seq-len 256 --batch-size 24

# Pushing 'base' on 12 GB — only with tight settings
python train.py --preset base --data data/train_large.txt \
    --char --epochs 5 --seq-len 256 --batch-size 4
```

VRAM tips:
1. **Lower `--batch-size` first**, then `--seq-len`, if you hit OOM. To keep a large effective batch without the VRAM, raise `--grad-accum` instead.
2. Mixed precision (AMP) is always on, so memory is already optimized.
3. 32 GB system RAM is plenty for BPE training on `train_large.txt` — VRAM is the bottleneck, not RAM.

---

## Checkpoints

- Saved to `--checkpoint-dir` (default `checkpoints/`): one rolling
  `<name>_train.pt` while training (weights + optimizer, resumable),
  `<name>_best.pt` for the best validation weights (weights only), and
  `<name>.pt` as the published final model.
- The tokenizer is saved alongside as `tokenizer.pkl`. Published `<name>.pt`
  models also embed the tokenizer, so generation can usually load them without
  a separate `--tokenizer` argument.
- On successful completion, `<name>.pt` is published from the **best-validation**
  weights (not the last epoch's) whenever a validation split exists; its
  `meta['weights_from']` records which. Both `<name>_train.pt` and
  `<name>_best.pt` are then deleted, so **a finished run leaves one file**
  (`--keep-best` keeps the best file too). If a run is stopped or crashes,
  both stay so it can be resumed.
- All checkpoint writes are atomic (temp file + rename): an interrupted save
  never leaves a truncated, unloadable `.pt` behind.
- **Architecture note:** the model now uses RoPE + SwiGLU + RMSNorm.
  Checkpoints from before that change won't load on `main`; check out the
  `v0-legacy-arch` tag to use them, then `git checkout main` to return.

---

## Best-use-case recipes

**A. "I just want to see it work" (minutes)**
```bash
python train.py --preset tiny --data data/alice.txt --char --epochs 50 --seq-len 128 --batch-size 32
python generate.py --checkpoint checkpoints/tiny.pt --prompt "Alice " --top-p 0.9
```

**B. "A decent model overnight on my 3060"**
```bash
python train.py --preset small --data data/train_large.txt --vocab-size 8000 --epochs 20 --seq-len 384 --batch-size 12
python generate.py --checkpoint checkpoints/small.pt --prompt "The " --max-tokens 300 --top-p 0.9 --repetition-penalty 1.2
```

**C. "Train on my own text"**
```bash
# Point --data at any .txt file (book, articles, code, chat logs...)
python train.py --preset small --data path/to/my_corpus.txt --char --epochs 30 --seq-len 256 --batch-size 16
```

**D. "Resume after Ctrl+C"**
```bash
python train.py --preset small --data data/train_large.txt --char --epochs 20 --resume checkpoints/small_train.pt
```

---

## Changing clothes in a photo (`scripts/change_clothes.py`)

Edit an outfit from a text prompt or a garment reference. A clothing parser
builds the initial mask, and inpainting edits the selected region. The tool
protects areas such as the face and detected hands during compositing. Inspect
the mask when accurate boundaries matter.

Two engines, picked automatically by what is in `checkpoints/`:

| | `flux` (default when present) | `sd15` |
|---|---|---|
| Model | FLUX.2 klein 4B, Apache-2.0 | Realistic Vision 5.1 inpainting + depth/edge ControlNets |
| Download | ~16 GB (`download_image_models.py --flux`) | ~8.5 GB |
| Per image (RTX 3060) | ~35 s single prompt, ~65 s `--upper`+`--lower` | ~60 s |
| Quality | body fit, anatomy, fabric and prompt-following are clearly better | ok |
| Extras | `--ref garment.jpg` puts a photographed garment on the person | `--lora`, `--sdxl` |

```bash
pip install -r requirements-image.txt
python scripts/download_image_models.py --flux            # add --flux-dir D:/models/flux2-klein-4b to keep it off C:
python scripts/change_clothes.py photo.jpg "a red summer dress" --num 4
python scripts/change_clothes.py photo.jpg --upper "a white linen shirt" --lower "beige chinos"
python scripts/change_clothes.py photo.jpg "the t-shirt from the reference" --parts upper --cover-arms --ref shirt.jpg
python scripts/change_clothes.py photo.jpg "a navy suit with a white shirt" --cover-arms --engine sd15
```

| Flag | Meaning |
|---|---|
| `"prompt"` + `--parts upper\|lower\|full` | one description for the whole outfit (default `full`) - best for dresses, sarees, suits |
| `--upper "..." --lower "..."` | separate passes per garment, so colours/fabrics don't blend between them |
| `--ref photo.jpg` | flux: a photo of the garment to wear; describe it briefly in the prompt too |
| `--cover-arms` / `--cover-legs` | also repaint bare skin (sleeves over a tank top, trousers over a skirt); hands are still protected |
| `--no-auto-cover` | by default the two above switch on by themselves when the prompt names sleeves (jacket, shirt, tee, suit...) or long legwear (jeans, trousers, maxi...); this keeps bare arms/legs as they are |
| `--expose` / `--no-expose` | repaint the bare torso above the old neckline, so a top that shows more skin than the old one has somewhere to go. On by itself for bikini, swimsuit, tube top, bandeau, halter, bralette, crop top, strapless, spaghetti strap, off-shoulder. Without it a bikini over a strapless top is painted inside the old neckline and the cups come out sliced off |
| `--grow N` | widen the mask (default 20 px) so the new garment can take its own shape |
| `--no-neckline` | keep the old neckline exactly (by default shoulders/neck are repainted so any collar or straps are possible) |
| `--no-coverage` | skip the measured body-coverage plan (`scripts/coverage.py`). By default the mask is kept out of bare skin the requested garment does not cover, so a saree or crop top keeps its bare midriff and a strapless top keeps its shoulders |
| `--no-skin-tone` | do not measure the subject's skin tone and put it in the prompt |
| `--num N` / `--seed S` | number of variations / reproducible seed |
| `--engine flux\|sd15` | force an engine; `--lora` and `--sdxl` imply `sd15` |
| `--steps` / `--guidance` / `--res` | per-engine defaults: flux 4 / 1.0 / 1024, sd15 30 / 7.0 / 768 |
| `--hires` / `--refine-strength` / `--no-control` / `--depth-scale` / `--edge-scale` | sd15 only: refine pass and ControlNet weights |
| `--mask-only` | write `<name>_mask.png` and stop, to check what will be repainted |

Outputs go to `outputs/clothes/`. Only use it on photos of yourself or people who have agreed to it.

Weights live in `checkpoints/` (gitignored). Fetch them once with
`python scripts/download_image_models.py [--flux]`; after that everything runs offline.
The FLUX outfit path was tested on a 12 GB RTX 3060. The Studio worker moves
the text encoder and transformer between VRAM and system RAM. It can reuse
loaded models and cached prompt embeddings across jobs. Startup time and memory
vary with the model, device, resolution, and whether the requested prompt is cached.

### Image Studio (web UI)

The Studio server serves Text Studio at the root and Image Studio at `/image`.
Both routes share server dependencies. Install the image requirements for
image jobs and fetch the weights used by your selected engine.

```powershell
python -m pip install -r requirements-image.txt
python scripts/download_image_models.py
python -m webui.server
```

Open [Image Studio](http://127.0.0.1:8000/image). Add `--flux` to the download
command for FLUX.2 klein 4B. The standard download includes SegFormer, SD 1.5,
MediaPipe landmarks, and SAM 2.1. Sapiens is optional via `--sapiens`. Its
weights carry a non-commercial license. [Model details](GARMENT_MODEL.md#identity)

| Tab | Workflow |
|---|---|
| **Outfit** | Upload a photo, choose one prompt, separate top and bottom prompts, or a garment reference with FLUX. Preview the mask before generating. |
| **Remove** | Start with the photo uploaded in Outfit. Use parser detection, SAM point selection, or the mask brush. Dry-run the final mask before inpainting and repeat the preview after mask edits. [Object removal workflow](OBJECT_REMOVAL.md#use-the-remove-tab) |
| **Identity** | Upload photos of one consenting person, name and train the LoRA, then sample with it. [Identity LoRA commands](#teaching-it-one-person-scriptstrain_identity_lorapy) |
| **Inspect** | Build and review measurement overlays, tune thresholds, and attach notes to individual photos. [Inspection inputs and outputs](BODY_DATASET.md#inspect-measurements-in-studio) |

On Windows, `run.bat` and `run_webui.bat` launch the same server from the
repository root. For a custom port, use `python -m webui.server --port 8001`
and open that address manually.

### Teaching it one person (`scripts/train_identity_lora.py`)

DreamBooth-style LoRA on Realistic Vision 5.1 from a folder of photos of one person.
Auto-crops a person shot and a face close-up per photo, trains only rank-16 adapters on
the UNet attention (3.2M params, ~2.2 GB VRAM, ~7 min for 800 steps on a 3060), then
renders sample images.

```bash
python scripts/train_identity_lora.py --images "C:/photos/me" --name me
python scripts/train_identity_lora.py --name me --sample-only --prompt "photo of ohwx person hiking"
python scripts/change_clothes.py photo.jpg "a navy suit" --lora checkpoints/lora/me
```

Output: `checkpoints/lora/me/` with `pytorch_lora_weights.safetensors`, `token.txt`
(`ohwx person` - use it in prompts), `train_crops/` (inspect these!) and `samples/`.
Likeness scales with data: 3 clear faces gives "same kind of person"; 10-15 sharp,
varied, overlay-free face photos gives a recognisable identity. Then raise `--steps`
to 1200-1500. Only for your own photos or people who have agreed.

## Windows training monitor

Write the trainer's console output to a file, then point the CLI watcher or
the local browser monitor at that same file. The second terminal can run either
monitor command while the trainer is running.

```powershell
# Terminal 1
$env:PYTHONIOENCODING = 'utf-8'
cmd /d /c 'python -u train.py --config configs/retrain_v2.json --data data/prepared/train.txt --val-data data/prepared/val.txt > data/train.log 2>&1'

# Terminal 2, choose either command
python scripts/watch_training.py --log data/train.log --watch
python scripts/monitor_server.py --log data/train.log --checkpoint checkpoints/medium186_v2_train.pt --published checkpoints/medium186_v2.pt
```

The browser monitor defaults to [127.0.0.1:8899](http://127.0.0.1:8899/).
Add `--teach-json data/teach_progress.json` to follow progress written by
`teach_domain.py --progress-json data/teach_progress.json`.

The checked-in `data/*.cmd` supervisors and Task Scheduler XML files refer to
the original Windows checkout and run names. Review their paths and checkpoint
names before reusing them. `gpu-watchdog.ps1` is a separate GPU recovery tool.
It can restart Windows after an unrecovered driver failure. Use `-NoRestart`
when you only want diagnostics.

## Troubleshooting

| Symptom | Fix |
|---------|-----|
| `CUDA out of memory` | Lower `--batch-size`, then `--seq-len`. Use a smaller preset. |
| `CUDA not available` | Training/generation require an NVIDIA GPU + CUDA build of PyTorch. |
| `No module named 'PIL'` or `'numpy'` starting Studio | Install `pillow` and `numpy` into the same virtual environment. |
| A mask changed after the dry run | Preview the edited mask again before running removal. |
| Old checkpoint won't load | It's the legacy architecture — `git checkout v0-legacy-arch`. |
| Garbled / wrong-vocab output | Tokenizer doesn't match the checkpoint. Pass the correct `--tokenizer`. |
| Output repeats/loops | Add `--repetition-penalty 1.2` and/or `--top-p 0.9`. |
| `torch.compile` warning | Harmless — it falls back to eager if Triton isn't available. |
| Tiny dataset warning | `batch_size` was capped to the dataset size; use more data or smaller `--seq-len`. |
