"""VisionForge - the garment vision model.

Naming
------
This project contains two unrelated models and they are not to be confused:

  * **NeuralForge** (`neuralforge/`) - a decoder-only transformer language model, 1.06M parameters,
    trained from scratch in PyTorch. It reads and writes text. It has nothing to do with images and
    is not used by any of the code here.
  * **VisionForge** (this package) - the garment vision model. A SegFormer-B2 semantic segmentation
    network, 27.36M parameters, 18 output classes, that reads an image and assigns a class to every
    pixel. This is the model behind Studio's Inspector and the garment measurements.

They share a repository and nothing else. Neither is a component of the other, and a change to one
never requires a change to the other.

What this package is for
------------------------
It exists so the garment class map has ONE definition instead of the copy-pasted dict that had
accumulated in a dozen scripts. That duplication was not merely untidy: the ids are load-bearing for
every label map, every evaluation and Studio's `segment()`, so a divergence between two copies is a
silent correctness bug rather than a style complaint.

Nothing here loads a model or touches the GPU. It is configuration and naming only.
"""
from __future__ import annotations

from .config import (BRAND, BASE_MODEL, GARMENT_COLOURS, GARMENT_ID, GARMENT_NAMES,
                     NUM_CLASSES, STOCK_MODEL, __version__, best_checkpoint, class_colour,
                     describe)

__all__ = ["BRAND", "BASE_MODEL", "GARMENT_COLOURS", "GARMENT_ID", "GARMENT_NAMES",
           "NUM_CLASSES", "STOCK_MODEL", "__version__", "best_checkpoint", "class_colour",
           "describe"]