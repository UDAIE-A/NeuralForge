"""
Data loading utilities for NeuralForge training.
"""

import os
import torch
from torch.utils.data import Dataset, DataLoader
from typing import List, Optional, Tuple, Union


def _read_single_text(data: str) -> str:
    """Return raw text from a file path or a literal string."""
    if os.path.exists(data):
        with open(data, 'r', encoding='utf-8') as f:
            return f.read()
    return data


def read_text_input(data: Union[str, List[str], Tuple[str, ...]]) -> str:
    """Read one or more text inputs into a single training corpus."""
    if isinstance(data, (list, tuple)):
        parts = []
        for item in data:
            text = _read_single_text(item)
            if text:
                parts.append(text)
        return "\n\n".join(parts)
    return _read_single_text(data)


class TextDataset(Dataset):
    """
    Dataset for language modeling.
    
    Loads text files and tokenizes them into fixed-length sequences.
    """
    
    def __init__(
        self,
        data: str,
        tokenizer,
        seq_len: int = 512,
        stride: int = 256
    ):
        """
        Args:
            data: Raw text string or path to text file
            tokenizer: Tokenizer instance
            seq_len: Sequence length for training
            stride: Stride for sliding window
        """
        self.seq_len = seq_len
        self.stride = stride
        self.tokenizer = tokenizer
        
        # Load data
        text = read_text_input(data)
        
        # Tokenize
        print(f"Tokenizing {len(text)} characters...")
        self.tokens = tokenizer.encode(text, add_special_tokens=False)
        print(f"Got {len(self.tokens)} tokens")
        
        # Calculate number of sequences
        self.num_sequences = max(0, (len(self.tokens) - seq_len) // stride + 1)
        print(f"Created {self.num_sequences} sequences of length {seq_len}")
        if self.num_sequences == 0:
            raise ValueError(
                f"Corpus is too small ({len(self.tokens):,} tokens) for "
                f"seq_len={seq_len} - add more data or lower --seq-len"
            )
    
    def __len__(self) -> int:
        return self.num_sequences
    
    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        start = idx * self.stride
        end = start + self.seq_len + 1
        
        # Get sequence
        chunk = self.tokens[start:end]

        # Pad if necessary. Inputs are padded with <pad> (0), but the matching
        # targets are padded with -1 so cross_entropy(ignore_index=-1) skips
        # them - otherwise the model would be trained to predict <pad>.
        pad = self.seq_len + 1 - len(chunk)
        x_ids = chunk[:-1] if pad <= 0 else chunk[:-1] + [0] * pad
        y_ids = chunk[1:] if pad <= 0 else chunk[1:] + [-1] * pad

        # Input and target (shifted by 1)
        x = torch.tensor(x_ids[:self.seq_len], dtype=torch.long)
        y = torch.tensor(y_ids[:self.seq_len], dtype=torch.long)

        return x, y


def create_dataloaders(
    train_data: Union[str, List[str], Tuple[str, ...]],
    val_data: Optional[Union[str, List[str], Tuple[str, ...]]],
    tokenizer,
    seq_len: int = 512,
    batch_size: int = 32,
    stride: Optional[int] = None,
    num_workers: int = 8,
    val_fraction: float = 0.05,
) -> Tuple[DataLoader, Optional[DataLoader]]:
    """
    Create train and validation dataloaders.
    
    Args:
        train_data: Training text, file path, or list of file paths
        val_data: Validation text, file path, or list of file paths (optional)
        tokenizer: Tokenizer instance
        seq_len: Sequence length
        batch_size: Batch size
        stride: Stride for sliding window
        num_workers: Number of data loading workers
        
    Returns:
        (train_loader, val_loader)
    """
    # Default to non-overlapping windows. A stride below seq_len shows every
    # token multiple times per epoch (the old default of 256 against a 512
    # seq_len doubled it), which inflates apparent progress and accelerates
    # memorization.
    if stride is None:
        stride = seq_len

    # If no explicit validation data is given, hold out the tail of the
    # training text as a contiguous validation split so named best/final
    # validation loss are actually meaningful. Split on raw text (not on
    # overlapping strided sequences) to avoid train/val leakage.
    if val_data is None and val_fraction > 0:
        full_text = read_text_input(train_data)
        split_at = int(len(full_text) * (1 - val_fraction))
        train_text_split, val_text = full_text[:split_at], full_text[split_at:]
        if len(val_text) > seq_len:
            print(f"  Auto val split: {len(train_text_split):,} train / {len(val_text):,} val chars")
            train_data, val_data = train_text_split, val_text

    train_dataset = TextDataset(train_data, tokenizer, seq_len, stride)

    # Cap batch size to dataset size
    effective_batch_size = min(batch_size, len(train_dataset))
    if effective_batch_size < batch_size:
        print(f"  Warning: batch_size {batch_size} > dataset size {len(train_dataset)}, using {effective_batch_size}")
    
    # persistent_workers/prefetch_factor are only valid with worker processes.
    worker_kwargs = (
        {'persistent_workers': True, 'prefetch_factor': 4} if num_workers > 0 else {}
    )

    use_pin = torch.cuda.is_available()
    train_loader = DataLoader(
        train_dataset,
        batch_size=effective_batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=use_pin,
        drop_last=False,
        **worker_kwargs
    )
    
    val_loader = None
    if val_data:
        val_dataset = TextDataset(val_data, tokenizer, seq_len, stride)
        if len(val_dataset) > 0:
            val_loader = DataLoader(
                val_dataset,
                batch_size=min(batch_size, len(val_dataset)),
                shuffle=False,
                num_workers=num_workers,
                pin_memory=use_pin
            )
    
    return train_loader, val_loader
