# BitNet b1.58 in NeuralForge — status

## The short version

`quantize=True` trains ternary weights correctly now. It does **not** reduce
VRAM yet, and it never will without further work. Do not adopt it for memory.

## Why it cannot cut VRAM today

`BitLinear` (`neuralforge/core/model.py`) quantises in the forward pass:

```python
scale = w.abs().mean(dim=1, keepdim=True).clamp_min(1e-8)
wq    = torch.clamp(torch.round(w / scale), -1.0, 1.0)
wd    = wq * scale                                    # dequantise
wd    = w + (wd - w).detach()                         # straight-through
return F.linear(x, wd, self.bias)                     # <-- still an fp32 GEMM
```

`self.weight` is stored fp32 and `F.linear` runs fp32. The ternary values are a
transient. Measured on a 186M-parameter model (RTX 3060):

| variant | resident weights | peak VRAM | decode |
|---------|------------------|-----------|--------|
| fp32 | 767 MB | 796 MB | 45.2 tok/s |
| fp16 | 385 MB | 404 MB | 40.4 tok/s |
| **BitLinear (`quantize=True`)** | **767 MB** | **833 MB** | **19.9 tok/s** |

Worse on memory *and* 2.3× slower. What actually helps is `--dtype fp16`
(see USAGE.md § Precision and VRAM) plus the reduced-precision KV cache.

To make ternary pay off you would additionally need: weights packed 4-per-int8
byte, a fused unpack+matmul kernel (Triton or CUDA), int8 activations, and an
int8 KV cache. b1.58's published wins are on CPU via `bitnet.cpp`.

## What is implemented

- Ternary weights in all transformer projections (attn q/k/v/o, ffn gate/up/down).
- Dequantised by the per-column absmean, with a straight-through estimator so
  gradients reach the fp32 master weights.
- Embeddings and the LM head stay dense and weight-tied, as in b1.58.
- `train.py --quantize`, must be trained from scratch (no checkpoint conversion).

Not implemented: int8 activations, packed storage, fused kernels, int8 KV cache.

## Bugs found and fixed (all three were silent)

Each trained and printed a plausible loss curve while doing nothing useful.

1. **`--quantize` was a no-op.** `train.py` parsed the flag and never assigned it
   to the config, so it trained a dense model.
2. **Dequantisation was missing.** The absmean was computed and discarded, feeding
   the matmul ternary weights 43.5× too large (activations 41.7×). The residual
   stream overflowed fp16 autocast and the loss went NaN after 7 steps.
3. **`_init_weights` skipped `BitLinear`.** It tests `isinstance(module, nn.Linear)`
   and `BitLinear` subclasses `nn.Module`, so ternary projections kept PyTorch's
   `kaiming_uniform` (std 0.051) instead of `normal(0, 0.02)` — a 2.6× init
   difference that would have confounded any dense-vs-ternary comparison.

Guarded by 7 checks in `scripts/verify_changes.py` §1c. Verified they fail when
the fixes are reverted.

## Measured quality: dense vs ternary

`scripts/bitnet_scale_test.py` trains matched dense/ternary pairs — identical
steps, batch, seq len, LR, seed and data — and reports the val-loss gap with a
standard deviation across seeds.

```bash
python scripts/bitnet_scale_test.py --steps 10000 --only tiny --levels dfull \
    --seeds 1234,5678,9012 --source data/combined_conv.txt
```

### Tuned run — 2.07M params, 39.6 tokens/param, 3 seeds

Corpus `combined_conv.txt` (clean chat, 0% `<unk>`), 10,000 steps = 81.9M tokens.

| | val loss |
|---|---|
| dense fp32 | 0.2199 ± 0.0004 |
| ternary W1.58 | 0.2254 ± 0.0003 |
| **gap (dense − ternary)** | **−0.0055 ± 0.0004** |

Dense wins all three seeds individually (−0.0059, −0.0054, −0.0051). The spread
is ~13 standard deviations from zero, so unlike the earlier single-seed grid this
is a reproducible effect, not noise.

### Qualitative: ternary collapses into repetition loops more often

Greedy samples from the same checkpoints, prompted with the chat format the
corpus uses:

| prompt | dense | ternary |
|---|---|---|
| `User: Hello!` | semi-coherent rambling | `- Pado, Pado, Pado, Pado, …` |
| `User: Can you explain what empathy means?` | repetitive but grammatical | `a person's person who are not a person` |
| `The three best ways…` | clean bullet list, correct canned answer | same structure, one line repeated |

Both reproduce the corpus's canned answers verbatim — the corpus is
programmatically templated, so memorisation is available to both. Ternary's
tendency to lock into a repeated token or phrase is the visible cost of the lower
information budget, and it matches the loss ranking.

### Two caveats that limit how far this can be pushed

**The validation set is not a clean holdout.** 98.9% of val lines appear verbatim
in train (`data.py` splits *contiguously*, taking the last 5%, and this corpus
repeats templated exchanges thousands of times). Val loss 0.22 is therefore a
memorisation score, not a generalisation score. The dense-vs-ternary comparison
stays internally valid — both are measured on the identical split with 3 seeds —
but the absolute number does not mean what it appears to. A deduplicated or
line-shuffled split is needed before quoting absolute loss.

**This does not test the scale premise.** b1.58's claim is that ternary's deficit
*shrinks* with scale. Testing that at a comparable 40 tokens/param on the `small`
preset (10.4M params) needs ~327M tokens ≈ 40k steps ≈ 2.1 h per run, ~13 h for a
3-seed grid, and even then lands ~50× short of the 1667 tokens/param that b1.58 2B4T
used. Not affordable on a 12 GB card.

### Earlier grid — undertrained, superseded

The first grid (2 models × 3 data levels × 1 seed, 3000 steps) is kept in
`runs/bitnet_scale_log.txt` for the record but should not be read as a quality
result. It had three defects: the corpus was pre-tokenized Wikipedia with 1.8%
`<unk>`; each run saw only 2.4 tokens/param, so neither model was trained; and one
seed cannot resolve a 1–2% gap. Its gaps flipped sign across cells and averaged
+0.027 nats — noise, and a good illustration of why error bars matter.

## Still no VRAM win

Everything above compares *quality*. None of it changes the headline: weights stay
fp32 and the GEMM stays fp32, so ternary inference is larger and ~2.3× slower than
fp16. Adopt `--dtype fp16` for memory; treat `--quantize` as a research flag.

## Reference

- Wang et al., *BitNet b1.58* / *BitNet b1.58 2B4T* (arXiv 2504.12285)
- Wang et al., *1-bit AI Infra* / `bitnet.cpp` (arXiv 2410.16144)