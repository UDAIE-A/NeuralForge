"""
Training loop for NeuralForge models with visual dashboard.
"""

import os
import sys
import time
import math
import glob
import importlib.util
import torch
import torch.nn as nn
from typing import Optional, Dict, Any, List
from torch.utils.data import DataLoader

from ..core.model import NeuralForge
from ..core.config import ModelConfig
from .checkpoint_io import atomic_save, remove_quietly


class CosineScheduleWithWarmup:
    """Learning rate scheduler with cosine decay and warmup."""
    
    def __init__(self, optimizer, warmup_steps: int, max_steps: int, min_lr: float = 1e-6):
        self.optimizer = optimizer
        self.warmup_steps = warmup_steps
        self.max_steps = max_steps
        self.min_lr = min_lr
        self.base_lrs = [group['lr'] for group in optimizer.param_groups]
        self.step_num = 0
    
    def step(self):
        self.step_num += 1
        lr = self._get_lr()
        for param_group, base_lr in zip(self.optimizer.param_groups, self.base_lrs):
            param_group['lr'] = lr * base_lr
    
    def _get_lr(self) -> float:
        if self.warmup_steps > 0 and self.step_num < self.warmup_steps:
            return self.step_num / self.warmup_steps
        denom = self.max_steps - self.warmup_steps
        if denom <= 0:
            return 1.0
        progress = min(max((self.step_num - self.warmup_steps) / denom, 0.0), 1.0)
        return self.min_lr + 0.5 * (1.0 - self.min_lr) * (1.0 + math.cos(math.pi * progress))


def _display_path(path: str) -> str:
    """Path relative to the cwd for messages, absolute when that is impossible.

    os.path.relpath raises ValueError on Windows when the path and the cwd are
    on different drives (checkpoints on C:, repo on D:), which used to crash
    the run right after the model had been published.
    """
    try:
        return os.path.relpath(path)
    except ValueError:
        return os.path.abspath(path)


def format_time(seconds: float) -> str:
    """Format seconds into human readable time."""
    if seconds < 60:
        return f"{seconds:.0f}s"
    elif seconds < 3600:
        m = int(seconds // 60)
        s = int(seconds % 60)
        return f"{m}m {s}s"
    else:
        h = int(seconds // 3600)
        m = int((seconds % 3600) // 60)
        return f"{h}h {m}m"


def make_bar(progress: float, width: int = 30, fill: str = "#", empty: str = "-") -> str:
    """Create a progress bar."""
    filled = int(width * progress)
    bar = fill * filled + empty * (width - filled)
    return f"[{bar}]"


_gpu_stats_cache: Dict[str, Any] = {'time': 0.0, 'stats': {}}


def get_gpu_stats(min_interval: float = 2.0) -> Dict[str, float]:
    """Get GPU memory and utilization stats.

    Shelling out to nvidia-smi every batch is expensive (a process spawn per
    step), so the result is cached and only refreshed every min_interval
    seconds.
    """
    if not torch.cuda.is_available():
        return {}

    now = time.time()
    if now - _gpu_stats_cache['time'] < min_interval and _gpu_stats_cache['stats']:
        return _gpu_stats_cache['stats']

    try:
        import subprocess
        result = subprocess.run(
            ['nvidia-smi', '--query-gpu=utilization.gpu,memory.used,memory.total,temperature.gpu',
             '--format=csv,noheader,nounits'],
            capture_output=True, text=True, timeout=5
        )
        if result.returncode == 0:
            parts = result.stdout.strip().split(', ')
            stats = {
                'gpu_util': float(parts[0]),
                'mem_used': float(parts[1]),
                'mem_total': float(parts[2]),
                'temp': float(parts[3]),
            }
            _gpu_stats_cache.update(time=now, stats=stats)
            return stats
    except Exception:
        pass
    mem_used = torch.cuda.memory_allocated() / 1024**2
    stats = {'gpu_util': 0, 'mem_used': mem_used, 'mem_total': 0, 'temp': 0}
    _gpu_stats_cache.update(time=now, stats=stats)
    return stats


class Trainer:
    """Trainer for NeuralForge models with visual dashboard."""
    
    def __init__(
        self,
        model: NeuralForge,
        config: ModelConfig,
        train_loader: DataLoader,
        val_loader: Optional[DataLoader] = None,
        checkpoint_dir: str = "checkpoints",
        log_interval: int = 1,
        eval_interval: int = 500,
        save_interval: Optional[int] = None,
        gradient_accumulation_steps: int = 1,
        compile_model: bool = True,
        metrics_callback=None,
        should_stop=None,
        model_name: str = "model",
        tokenizer=None,
        warmup_steps: Optional[int] = None,
        early_stopping_patience: Optional[int] = None,
        early_stopping_min_delta: float = 1e-4,
        max_steps: Optional[int] = None,
        keep_best: bool = False,
    ):
        self.model = model
        # Named-model checkpointing. While training we keep a single rolling
        # "<name>_train.pt" (full state, resumable) plus a weights-only
        # "<name>_best.pt"; on completion we publish a clean "<name>.pt" with
        # the tokenizer embedded and delete both, so a finished run leaves ONE
        # file. keep_best=True keeps "<name>_best.pt" as well.
        self.model_name = model_name
        self.keep_best = keep_best
        self.tokenizer = tokenizer
        # Optional hooks for external monitoring/control (e.g. the web UI).
        # metrics_callback(dict) is called each batch; should_stop() -> bool is
        # checked each batch to allow a cooperative early stop.
        self.metrics_callback = metrics_callback
        self.should_stop = should_stop
        self._stop_requested = False
        self.config = config
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.checkpoint_dir = checkpoint_dir
        self.log_interval = log_interval
        self.eval_interval = eval_interval
        # None -> adaptive: sized to the run in train() so every run gets a
        # consistent number of rolling <name>_train.pt saves (~30 per run)
        # regardless of whether it's 300 steps or 30,000.
        self.save_interval = save_interval
        self.gradient_accumulation_steps = gradient_accumulation_steps
        # Explicit warmup override (CLI --warmup-steps); None means adaptive.
        self.warmup_steps = warmup_steps
        # Early stopping: give up after N consecutive evaluations that fail to
        # improve validation loss by min_delta. Without this a run keeps going
        # long after validation has bottomed out, driving training loss toward
        # memorization (a completed run showed train 0.31 vs val 2.89).
        # None disables it.
        self.early_stopping_patience = early_stopping_patience
        self.early_stopping_min_delta = early_stopping_min_delta
        self._evals_without_improvement = 0
        self._early_stopped = False
        # Step number of the most recent evaluation / rolling save, so an interval is
        # triggered once per optimizer step rather than once per micro-batch under grad_accum.
        self._last_eval_step = None
        self._last_save_step = None
        # Hard cap on optimizer steps, independent of epochs. Lets a run be
        # sized in tokens ("~100M tokens" = N steps) rather than in passes
        # over the corpus. None means run the full epoch count.
        self.max_steps = max_steps
        self._step_limit_reached = False
        
        # Setup device - GPU only
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA not available. This model requires a GPU for training.")
        self.device = torch.device("cuda")
        # Enable TF32 matmul on Ampere+ GPUs (e.g. RTX 3060) for faster fp32 ops.
        try:
            torch.set_float32_matmul_precision("high")
        except Exception:
            pass
        self.model.to(self.device)

        # Optionally JIT-compile the model for a sizeable training speedup.
        # torch.compile needs Triton (often missing on Windows), so skip it
        # when Triton isn't installed - otherwise the first step stalls trying
        # to compile. Everything else (incl. FlashAttention SDPA) runs fine
        # in eager mode.
        if compile_model and importlib.util.find_spec("triton") is not None:
            try:
                self.model = torch.compile(self.model)
                print("  Model compiled with torch.compile")
            except Exception as e:
                print(f"  torch.compile unavailable, running eager ({e})")
        elif compile_model:
            print("  torch.compile skipped (Triton not installed); running eager")

        # Setup optimizer. Build it from the original module so the optimizer
        # also works cleanly when the model is wrapped by torch.compile.
        self.optimizer = model.get_optimizer(config)
        
        # Setup scheduler. max_steps is a placeholder here because the epoch
        # count isn't known until train() is called - it gets set there.
        self.scheduler = CosineScheduleWithWarmup(
            self.optimizer,
            warmup_steps=config.warmup_steps,
            max_steps=len(train_loader)
        )
        
        # Mixed precision: optional bf16 on Ampere+ (no GradScaler needed), else fp16 + GradScaler
        use_bf16 = bool(getattr(config, "bf16", False)) and torch.cuda.is_bf16_supported()
        self.amp_dtype = torch.bfloat16 if use_bf16 else torch.float16
        self.scaler = torch.amp.GradScaler('cuda', enabled=(self.amp_dtype == torch.float16))
        
        # Create checkpoint directory
        os.makedirs(checkpoint_dir, exist_ok=True)
        
        # Training state
        self.global_step = 0
        self.best_val_loss = float('inf')
        self.epoch_losses: List[float] = []
        self.train_start_time = None
    
    def _estimate_time(self, num_epochs: int) -> float:
        """Time a forward+backward pass to estimate total training time.

        Deliberately does NOT call the optimizer/scaler step, so the real
        weights and optimizer state are left untouched - the old version
        actually trained on this batch before the loop started.
        """
        print("  Estimating training time...")
        self.model.train()
        x, y = next(iter(self.train_loader))
        x = x.to(self.device)
        y = y.to(self.device)

        torch.cuda.synchronize()
        start = time.time()

        with torch.amp.autocast('cuda', dtype=self.amp_dtype):
            logits, loss, _ = self.model(x, targets=y)
        self.scaler.scale(loss).backward()

        torch.cuda.synchronize()
        batch_time = time.time() - start

        # Discard the gradients from this timing pass so the first real step
        # starts clean.
        self.optimizer.zero_grad(set_to_none=True)
        
        total_batches = len(self.train_loader) * num_epochs
        estimated = batch_time * total_batches
        
        del logits, loss, x, y
        torch.cuda.empty_cache()
        
        return estimated
    
    def _print_header(self, num_epochs: int, estimated_time: float):
        """Print training header."""
        gpu_name = torch.cuda.get_device_name(0)
        gpu_mem = torch.cuda.get_device_properties(0).total_memory / 1024**3
        n_params = self.model.count_parameters()
        
        print()
        print("=" * 70)
        print("  NEURALFORGE TRAINING")
        print("=" * 70)
        print(f"  GPU:         {gpu_name} ({gpu_mem:.1f} GB)")
        print(f"  Parameters:  {n_params:,} ({n_params/1e6:.2f}M)")
        print(f"  Dataset:     {len(self.train_loader.dataset):,} samples")
        print(f"  Batch size:  {self.train_loader.batch_size}")
        print(f"  Batches:     {len(self.train_loader)} per epoch")
        print(f"  Epochs:      {num_epochs}")
        print(f"  Seq length:  {self.config.max_seq_len}")
        print(f"  Save every:  {self.save_interval} steps (rolling {self.model_name}_train.pt)")
        print(f"  Est. time:   {format_time(estimated_time)}")
        print("=" * 70)
        print()
    
    def _print_batch_update(self, epoch: int, num_epochs: int, batch_idx: int, 
                            loss: float, lr: float, elapsed: float, batch_time: float,
                            tokens_per_sec: float):
        """Print batch update as a single line."""
        total_batches = len(self.train_loader)
        batch_progress = (batch_idx + 1) / total_batches
        
        # ETA
        if batch_idx > 0:
            avg_batch_time = elapsed / (batch_idx + 1)
            remaining = (total_batches - batch_idx - 1) + (num_epochs - epoch) * total_batches
            eta = avg_batch_time * remaining
        else:
            eta = 0
        
        # GPU stats
        gpu_stats = get_gpu_stats()
        gpu_util = gpu_stats.get('gpu_util', 0)
        mem_used = gpu_stats.get('mem_used', 0)
        mem_total = gpu_stats.get('mem_total', 0)
        temp = gpu_stats.get('temp', 0)
        
        bar = make_bar(batch_progress, width=30)
        
        mem_str = f"{mem_used:.0f}/{mem_total:.0f}MB" if mem_total > 0 else f"{mem_used:.0f}MB"
        
        line = (
            f"\r  Epoch {epoch:2d}/{num_epochs} | "
            f"{bar} {batch_progress*100:5.1f}% | "
            f"Loss: {loss:.4f} | "
            f"LR: {lr:.1e} | "
            f"{tokens_per_sec:,.0f} tok/s | "
            f"GPU: {gpu_util:.0f}% {mem_str} {temp:.0f}C | "
            f"ETA: {format_time(eta)}"
        )
        
        sys.stdout.write(line + "   ")
        sys.stdout.flush()
    
    def train_epoch(self, epoch: int, num_epochs: int):
        """Train for one epoch."""
        self.model.train()
        total_loss = 0
        epoch_start = time.time()
        
        self.optimizer.zero_grad()
        
        total_batches = len(self.train_loader)
        
        print(f"\n  Epoch {epoch}/{num_epochs} starting...")
        
        for batch_idx, (x, y) in enumerate(self.train_loader):
            batch_start = time.time()
            
            x = x.to(self.device)
            y = y.to(self.device)
            
            # Forward pass
            with torch.amp.autocast('cuda', dtype=self.amp_dtype):
                logits, loss, _ = self.model(x, targets=y)
                loss = loss / self.gradient_accumulation_steps
            
            # Backward pass
            self.scaler.scale(loss).backward()
            
            total_loss += loss.item() * self.gradient_accumulation_steps
            
            is_accum_boundary = (batch_idx + 1) % self.gradient_accumulation_steps == 0
            is_last_batch = (batch_idx + 1) == total_batches
            if is_accum_boundary or is_last_batch:
                self.scaler.unscale_(self.optimizer)
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
                self.scaler.step(self.optimizer)
                self.scaler.update()
                self.scheduler.step()
                self.optimizer.zero_grad(set_to_none=True)
                self.global_step += 1
                if self.max_steps is not None and self.global_step >= self.max_steps:
                    self._step_limit_reached = True
            
            batch_time = time.time() - batch_start
            elapsed = time.time() - epoch_start
            avg_loss = total_loss / (batch_idx + 1)
            lr = self.scheduler._get_lr() * self.scheduler.base_lrs[0]
            tokens_per_sec = (batch_idx + 1) * self.train_loader.batch_size * self.config.max_seq_len / max(elapsed, 0.001)
            
            # Print update every batch
            self._print_batch_update(epoch, num_epochs, batch_idx, avg_loss, lr, elapsed, batch_time, tokens_per_sec)

            # Push live metrics to any external listener (web UI)
            if self.metrics_callback is not None:
                gpu = get_gpu_stats()
                total_b = total_batches
                done = (epoch - 1) * total_b + batch_idx + 1
                remaining = num_epochs * total_b - done
                eta = (elapsed / max(batch_idx + 1, 1)) * remaining
                self.metrics_callback({
                    'epoch': epoch, 'num_epochs': num_epochs,
                    'batch': batch_idx + 1, 'total_batches': total_b,
                    'global_step': self.global_step,
                    'loss': avg_loss, 'lr': lr,
                    'tokens_per_sec': tokens_per_sec,
                    'gpu_util': gpu.get('gpu_util', 0),
                    'mem_used': gpu.get('mem_used', 0),
                    'mem_total': gpu.get('mem_total', 0),
                    'temp': gpu.get('temp', 0),
                    'eta': eta, 'elapsed': elapsed,
                })

            # Cooperative early stop (web UI stop button)
            if self.should_stop is not None and self.should_stop():
                self._stop_requested = True
                self.save_training()
                print(f"\n  >> Stop requested - saved {os.path.basename(self.training_path)} (resumable)")
                break

            # Evaluation.
            # Tracked with a last-evaluated marker rather than
            # `global_step % eval_interval == 0`: global_step only advances once per
            # OPTIMIZER step, so with gradient accumulation it holds the same value
            # for several consecutive batches. The modulo test was therefore true on
            # every one of them, and the same weights got evaluated 4 times in a row
            # at grad_accum 4. Identical scores cannot improve, so the early-stopping
            # patience counter burned down to zero on a single evaluation and killed
            # the run at 30% of epoch 1 - while reporting a "best val loss" that had
            # just been set.
            if (self.val_loader and self.global_step > 0
                    and self.global_step % self.eval_interval == 0
                    and self.global_step != self._last_eval_step):
                if self._evaluate_and_track(f"step {self.global_step}"):
                    self.save_training()
                    break

            # Roll the resumable training checkpoint periodically (once per optimizer step, never at step 0)
            if (self.global_step > 0
                    and self.global_step % self.save_interval == 0
                    and self.global_step != self._last_save_step):
                self._last_save_step = self.global_step
                self.save_training()

            if self._step_limit_reached:
                print(f"\n  >> Reached --max-steps ({self.max_steps}); ending run.")
                self.save_training()
                break
        
        # End of epoch
        avg_epoch_loss = total_loss / len(self.train_loader)
        self.epoch_losses.append(avg_epoch_loss)
        epoch_time = time.time() - epoch_start
        
        print()
        print(f"  Epoch {epoch}/{num_epochs} done | Loss: {avg_epoch_loss:.4f} | Time: {format_time(epoch_time)}")
        
        # Mini loss graph
        if len(self.epoch_losses) > 1:
            losses = self.epoch_losses[-20:]
            min_l = min(losses)
            max_l = max(losses)
            rng = max_l - min_l if max_l > min_l else 1
            print("  Loss trend: ", end="")
            chars = " .:-=+*#%@"
            for l in losses:
                h = min(int(10 * (l - min_l) / rng), 9)
                print(chars[h], end="")
            print()
        
        return avg_epoch_loss
    
    def _evaluate_and_track(self, label: str) -> bool:
        """Evaluate, save on improvement, update early-stopping state.

        Returns True when training should stop. Both the step-based and the
        epoch-based evaluation paths go through here so the best checkpoint and
        the patience counter can never disagree.
        """
        val_loss = self.evaluate()
        # Record the step here rather than at the call sites, so the epoch-end
        # evaluation and the step-interval one cannot both count the same step.
        self._last_eval_step = self.global_step
        improved = val_loss < self.best_val_loss - self.early_stopping_min_delta
        if val_loss < self.best_val_loss:
            self.best_val_loss = val_loss
            self.save_best()

        train_loss = self.epoch_losses[-1] if self.epoch_losses else None
        gap = f" | train {train_loss:.4f}" if train_loss is not None else ""
        marker = "  *best*" if improved else ""
        print(f"\n  >> {label} validation loss: {val_loss:.4f}{gap}{marker}")

        # A large train/val gap is the signature of memorization; say so once
        # it is unambiguous rather than letting the run look healthy.
        if train_loss is not None and train_loss > 0 and val_loss > 2.0 * train_loss:
            print(f"     Warning: validation loss is {val_loss / train_loss:.1f}x "
                  f"training loss - the model is memorizing the corpus. "
                  f"Consider more data, higher --dropout, or fewer epochs.")

        if self.early_stopping_patience is None:
            self.model.train()
            return False

        if improved:
            self._evals_without_improvement = 0
        else:
            self._evals_without_improvement += 1
            print(f"     No improvement for {self._evals_without_improvement}"
                  f"/{self.early_stopping_patience} evaluations")

        self.model.train()
        if self._evals_without_improvement >= self.early_stopping_patience:
            self._early_stopped = True
            print(f"\n  >> Early stop: validation loss has not improved for "
                  f"{self.early_stopping_patience} evaluations "
                  f"(best {self.best_val_loss:.4f}).")
            return True
        return False

    @torch.no_grad()
    def evaluate(self) -> float:
        """Evaluate on validation set."""
        self.model.eval()
        total_loss = 0
        num_batches = 0
        for x, y in self.val_loader:
            x = x.to(self.device)
            y = y.to(self.device)
            with torch.amp.autocast('cuda', dtype=self.amp_dtype):
                _, loss, _ = self.model(x, targets=y)
            total_loss += loss.item()
            num_batches += 1
        return total_loss / max(num_batches, 1)
    
    def train(self, num_epochs: int = 10):
        """Full training loop."""
        self.train_start_time = time.time()

        # Now that we know how many epochs we're running, size the LR decay to
        # the real number of optimizer steps so cosine decay actually completes.
        steps_per_epoch = math.ceil(len(self.train_loader) / self.gradient_accumulation_steps)
        optimizer_steps = max(1, steps_per_epoch * num_epochs)
        # Size the LR decay to the steps that will ACTUALLY run, so a
        # step-capped run still completes its cosine schedule.
        if self.max_steps is not None:
            optimizer_steps = min(optimizer_steps, self.max_steps)
        # Cap warmup at ~10% of the run: the config default is 4000 steps,
        # which is longer than most short runs - the LR would keep ramping and
        # never reach cosine decay (wasting the whole run at tiny LR).
        if self.warmup_steps is None:
            self.scheduler.warmup_steps = min(
                self.config.warmup_steps, max(1, optimizer_steps // 10)
            )
        else:
            self.scheduler.warmup_steps = self.warmup_steps
        self.scheduler.max_steps = max(self.scheduler.warmup_steps + 1, optimizer_steps)

        # Adaptive checkpoint cadence: ~30 rolling saves per run, so a 300-step
        # run saves every 10 steps and a 3000-step run every 100.
        if self.save_interval is None:
            self.save_interval = max(1, optimizer_steps // 30)

        estimated_time = self._estimate_time(num_epochs)
        self._print_header(num_epochs, estimated_time)
        
        try:
            for epoch in range(1, num_epochs + 1):
                train_loss = self.train_epoch(epoch, num_epochs)
                if self._stop_requested:
                    print("\n  Training stopped early by request.")
                    break
                if self._early_stopped or self._step_limit_reached:
                    break
                # Roll the resumable training checkpoint (single file)
                self.save_training()
                # Evaluate at the end of every epoch so the best model is saved
                # reliably even on short runs (step-based eval can never fire).
                if self.val_loader and self._evaluate_and_track(f"epoch {epoch}"):
                    break

            # Publish the clean final model and remove the training checkpoint.
            # An early stop still publishes: the best weights are on disk and
            # that is exactly the artifact worth keeping.
            if not self._stop_requested:
                self.publish()

            total_time = time.time() - self.train_start_time
            print()
            print("=" * 70)
            if self._stop_requested:
                headline = "  TRAINING STOPPED"
            elif self._early_stopped:
                headline = "  TRAINING COMPLETE (early stop)"
            else:
                headline = "  TRAINING COMPLETE"
            print(headline)
            print("=" * 70)
            print(f"  Total time:    {format_time(total_time)}")
            if self.epoch_losses:
                print(f"  Final loss:    {self.epoch_losses[-1]:.4f}")
            print(f"  Best val loss: {self.best_val_loss:.4f}")
            print(f"  Total steps:   {self.global_step}")
            if not self._stop_requested:
                print(f"  Model:         {_display_path(self.published_path)}")
            else:
                print(f"  Resume:        python train.py --resume {_display_path(self.training_path)}")
            print("=" * 70)
            
        except KeyboardInterrupt:
            # Save resumable progress before exiting (single rolling file)
            self.save_training()

            total_time = time.time() - self.train_start_time
            print()
            print()
            print("=" * 70)
            print("  TRAINING STOPPED BY USER")
            print("=" * 70)
            print(f"  Time:      {format_time(total_time)}")
            print(f"  Steps:     {self.global_step}")
            last_loss = f"{self.epoch_losses[-1]:.4f}" if self.epoch_losses else "N/A"
            print(f"  Last loss: {last_loss}")
            print(f"  Saved:     {_display_path(self.training_path)}")
            print(f"  Resume:    python train.py --resume {_display_path(self.training_path)}")
            print("=" * 70)
    
    def _unwrapped_model(self):
        """Return the underlying module, unwrapping torch.compile if present."""
        return getattr(self.model, '_orig_mod', self.model)

    # --- paths for the named-model artifacts ------------------------------
    @property
    def training_path(self):
        return os.path.join(self.checkpoint_dir, f"{self.model_name}_train.pt")

    @property
    def best_path(self):
        return os.path.join(self.checkpoint_dir, f"{self.model_name}_best.pt")

    @property
    def published_path(self):
        return os.path.join(self.checkpoint_dir, f"{self.model_name}.pt")

    def _full_checkpoint(self):
        """Full, resumable state (weights + optimizer + scheduler)."""
        return {
            'model_state_dict': self._unwrapped_model().state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'scheduler_state_dict': {'step_num': self.scheduler.step_num},
            'global_step': self.global_step,
            'best_val_loss': self.best_val_loss,
            'config': self.config,
        }

    def save_training(self):
        """Overwrite the single rolling training checkpoint (resumable)."""
        atomic_save(self._full_checkpoint(), self.training_path)

    def save_best(self):
        """Overwrite the best-by-validation weights.

        Weights only: resuming always goes through "<name>_train.pt", so
        optimizer state here just tripled the file (743 MB -> 2.2 GB for the
        186M model) for something publish() never reads.
        """
        atomic_save({
            'model_state_dict': self._unwrapped_model().state_dict(),
            'global_step': self.global_step,
            'best_val_loss': self.best_val_loss,
            'config': self.config,
        }, self.best_path)

    def publish(self):
        """Write the clean, self-contained final model and drop training state.

        The published "<name>.pt" holds weights + config + the embedded
        tokenizer + metadata - no optimizer state - so it's a small, portable
        artifact.

        The weights published are the BEST-VALIDATION ones whenever a
        validation split exists, not the last epoch's. Publishing the final
        epoch meant that on an overfitting run - the normal case once training
        loss falls well below validation loss - the artifact you kept was the
        most-overfit checkpoint, and deleting "<name>_best.pt" immediately
        afterwards destroyed the only good copy.

        Because the published file now carries those best weights (and
        meta records where they came from), "<name>_best.pt" is a byte-for-byte
        duplicate once the publish has landed, and is removed along with the
        resumable "<name>_train.pt" - a finished run leaves one file, not
        three. The write is atomic, so nothing is deleted unless the published
        file is complete. Pass keep_best=True to keep "<name>_best.pt".
        """
        source = 'final epoch'
        state_dict = self._unwrapped_model().state_dict()
        if os.path.exists(self.best_path):
            try:
                best = torch.load(self.best_path, map_location='cpu', weights_only=False)
                state_dict = best['model_state_dict']
                source = f"best val loss {self.best_val_loss:.4f}"
            except Exception as e:  # corrupt/partial best file - fall back
                print(f"  Warning: could not read {os.path.basename(self.best_path)}"
                      f" ({e}); publishing final-epoch weights instead")

        artifact = {
            'model_state_dict': state_dict,
            'config': self.config,
            'tokenizer_obj': self.tokenizer,
            'meta': {
                'name': self.model_name,
                'epochs': len(self.epoch_losses),
                'final_loss': self.epoch_losses[-1] if self.epoch_losses else None,
                'best_val_loss': None if self.best_val_loss == float('inf') else self.best_val_loss,
                'global_step': self.global_step,
                'weights_from': source,
                'created': time.strftime('%Y-%m-%d %H:%M:%S'),
            },
        }
        atomic_save(artifact, self.published_path)
        remove_quietly(self.training_path)
        if not self.keep_best:
            remove_quietly(self.best_path)
        print(f"  Published model -> {_display_path(self.published_path)} "
              f"[weights: {source}]")

    def load_checkpoint(self, path: str):
        """Resume from a full checkpoint (e.g. <name>_train.pt)."""
        # Load onto CPU first to avoid a 2-3x VRAM spike on GPU during resume.
        checkpoint = torch.load(path, map_location='cpu', weights_only=False)
        self._unwrapped_model().load_state_dict(checkpoint['model_state_dict'])
        if 'optimizer_state_dict' in checkpoint:
            self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
            self.scheduler.step_num = checkpoint['scheduler_state_dict']['step_num']
            self.global_step = checkpoint['global_step']
            self.best_val_loss = checkpoint['best_val_loss']
            print(f"  Resumed from step {self.global_step}")
        else:
            print("  Loaded published weights (no optimizer state to resume)")
