# NeuralForge

NeuralForge is a decoder-only language model implemented in PyTorch and trained
from random initialization. The repository also includes VisionForge, a garment
segmentation workflow, and Image Studio, which uses pretrained image models for
outfit editing, object removal, and identity LoRA.

## Train and generate

The commands below use PowerShell. Install a CUDA-enabled PyTorch build for your
GPU. This checkout was verified with Python 3.12 and a CUDA 12.6 PyTorch build.

```powershell
git clone https://github.com/UDAIE-A/NeuralForge.git
cd NeuralForge
python -m venv venv
.\venv\Scripts\Activate.ps1
python -m pip install torch --index-url https://download.pytorch.org/whl/cu126
python -m pip install -r requirements.txt
python -c "import torch; print(torch.cuda.is_available())"
```

Save a UTF-8 text corpus as `data/train.txt` before training. A few pages are
enough for this character-level smoke run. Training and text generation require
CUDA, and the repository does not ship the training corpus or model checkpoints.

```powershell
python train.py --preset tiny --name first-run --data data/train.txt --char --seq-len 128 --batch-size 8 --max-steps 20 --no-compile
python generate.py --checkpoint checkpoints/first-run.pt --prompt "Once upon a time" --max-tokens 30
```

Training writes a resumable `<name>_train.pt` and publishes `<name>.pt` when the
run completes. Published checkpoints embed the tokenizer. For a longer run,
use a [run config](configs), prepare a separate validation split, and evaluate the
checkpoint on the tasks you care about. [Corpus preparation and evaluation](docs/USAGE.md#preparing-the-corpus-and-why)

## Run Studio

```powershell
python -m pip install numpy pillow
python -m webui.server
```

On Windows, `run.bat` or `run_webui.bat` starts the same server and opens the
browser at the default address.

- **Text Studio** offers streaming chat, sampling controls, training progress,
  and live feedback. [Open Text Studio](http://127.0.0.1:8000/)
- **Image Studio** has Outfit, Remove, Identity, and Inspect tabs. Outfit
  supports mask previews and garment references. Remove lets you select or
  paint a mask and dry-run it before inpainting. Identity trains and samples
  image LoRAs. Inspect reviews measurement failures from a local analysis set.
  [Open Image Studio](http://127.0.0.1:8000/image)

For image editing, install the optional image dependencies and download the
image weights. The downloader fetches the standard image stack. Add `--flux`
for FLUX.2 klein 4B. [Image setup and workflows](docs/USAGE.md#image-studio-web-ui)

```powershell
python -m pip install -r requirements-image.txt
python scripts/download_image_models.py --flux
```

## Documentation

| Guide | Topics |
|---|---|
| [Usage](docs/USAGE.md) | Training, generation, checkpoint compatibility, corpus preparation, live teaching, and Windows monitoring |
| [BitNet](docs/BITNET.md) | Ternary-weight experiments and their memory and quality trade-offs |
| [VisionForge](docs/GARMENT_MODEL.md) | Garment labels, annotation, SegFormer training, and subject holdouts |
| [Object removal](docs/OBJECT_REMOVAL.md) | Mask selection, dry runs, inpainting, and measured limitations |
| [Body measurement datasets](docs/BODY_DATASET.md) | Fit and body targets, dataset validation, and reproducibility |
| [Body coverage findings](docs/BODY_COVERAGE_FINDINGS.md) | Coverage masks and outfit regression notes |
| [Diagnostics](docs/DIAGNOSTICS.md) | Image checks, expected outputs, and regression suites |

## Text model capabilities

- RoPE, SwiGLU, RMSNorm, and PyTorch scaled dot-product attention.
- Whitespace-preserving BPE and character-level tokenizers.
- Mixed-precision training, optional activation checkpointing, and sparse Mixture of Experts.
- FP16 and BF16 generation, an optional INT8 KV cache, CPU offloading, and greedy prompt-lookup decoding.
- Live feedback and offline LoRA teaching with separate checks for taught and held-out examples.
- Single-GPU training, with presets from `tiny` to `xxl`. The larger presets need
  more memory. [Model presets and training options](docs/USAGE.md#model-presets)

## Verify a checkout

```powershell
python scripts/verify_changes.py
```

The suite runs short CUDA training jobs and checks tokenizer compatibility,
checkpoint publishing, corpus preparation, and evaluation. The optional
checkpoint evaluation skips when no eligible local checkpoint exists. When it
runs on a legacy tokenizer that collapses newlines, the newline check reports
that failure. Image tests have separate fixture and model requirements.
[Image regression suites](docs/DIAGNOSTICS.md#regression-suites)

## Repository layout

| Path | Contents |
|---|---|
| `neuralforge/` | Text model, tokenizers, trainer, and online learning |
| `visionforge/` | Garment taxonomy and checkpoint metadata |
| `train.py`, `generate.py`, `learn.py` | Text training, generation, and live teaching |
| `configs/` | Text training configurations |
| `scripts/` | Corpus, evaluation, garment, and diagnostic tools |
| `webui/` | Local Studio server and pages |
| `data/`, `checkpoints/`, `outputs/` | Corpus inputs, model files, and generated results |

## License

MIT License - see [LICENSE](LICENSE) for details.

## Author

**UDAIE-A** - [GitHub](https://github.com/UDAIE-A)
