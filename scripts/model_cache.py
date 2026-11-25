"""Keep loaded models between runs, and let a run be cancelled without killing the process.

Command-line use is unchanged: KEEP is False, so get() just calls the loader and every model
is dropped when the script ends. The Image Studio worker (scripts/studio_worker.py) sets KEEP,
so SegFormer, SAM 2.1, Sapiens, Depth Anything and the inpainting pipeline stay on the GPU
from one job to the next; clear() releases them all. FLUX does not fit beside the rest on a
12 GB card, so change_clothes.py calls drop_except() to make room for it (and to evict it
again before an SD1.5 job).

Strata-style tiered caching (VRAM <-> CPU RAM): when KEEP is True and drop_except() evicts
a model from the GPU to free VRAM, it demotes the model to a warm CPU RAM tier instead of
deleting it from memory (subject to free RAM headroom). Promoting a warm model back to GPU
takes ~1-3 s over PCIe rather than ~60 s of cold disk reads.

CANCEL is set by the worker when the user presses Stop. Long loops call check_cancel() and
diffusion calls cancel_callback() every step, so a run stops within one step and the models
stay loaded.
"""

from __future__ import annotations

import gc
import threading
from collections import OrderedDict

KEEP = False
_cache: dict = {}
_ram_cache: OrderedDict = OrderedDict()
_lock = threading.RLock()
CANCEL = threading.Event()
_MIN_FREE_RAM_BYTES = 4 * 1024**3  # leave >= 4 GB system RAM headroom


class Cancelled(Exception):
    """Raised inside a run when the user pressed Stop."""


def _free_ram_bytes() -> int | None:
    try:
        import psutil
        return int(psutil.virtual_memory().available)
    except Exception:
        pass
    try:
        import ctypes

        class _MEMSTAT(ctypes.Structure):
            _fields_ = [
                ("dwLength", ctypes.c_ulong),
                ("dwMemoryLoad", ctypes.c_ulong),
                ("ullTotalPhys", ctypes.c_ulonglong),
                ("ullAvailPhys", ctypes.c_ulonglong),
                ("ullTotalPageFile", ctypes.c_ulonglong),
                ("ullAvailPageFile", ctypes.c_ulonglong),
                ("ullTotalVirtual", ctypes.c_ulonglong),
                ("ullAvailVirtual", ctypes.c_ulonglong),
                ("sullAvailExtendedVirtual", ctypes.c_ulonglong),
            ]

        st = _MEMSTAT()
        st.dwLength = ctypes.sizeof(_MEMSTAT)
        if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(st)):
            return int(st.ullAvailPhys)
    except Exception:
        pass
    return None


def _move_cached(key, obj, to_cpu: bool) -> bool:
    """Move a cached model/pipeline between GPU VRAM and CPU RAM. Returns True if handled."""
    kind = key[0] if isinstance(key, tuple) and key else ""
    try:
        if kind == "flux":
            if to_cpu:
                for attr in ("transformer", "vae", "text_encoder"):
                    mod = getattr(obj, attr, None)
                    if mod is not None:
                        mod.to("cpu")
            else:
                # load_flux() explicitly manages transformer/vae vs text_encoder so both
                # 7+ GB components never land on a 12 GB GPU at once.
                pass
            return True
        if kind == "inpaint":
            sdxl = bool(key[2]) if len(key) > 2 else False
            gen_dev = key[4] if len(key) > 4 else "cuda"
            if sdxl and gen_dev == "cuda":
                if to_cpu and hasattr(obj, "maybe_free_model_hooks"):
                    obj.maybe_free_model_hooks()
                elif not to_cpu and hasattr(obj, "enable_model_cpu_offload"):
                    obj.enable_model_cpu_offload()
            else:
                obj.to("cpu" if to_cpu else gen_dev)
            return True
        if kind == "sam2.1":
            dev = key[1] if len(key) > 1 else "cuda"
            obj.model.to("cpu" if to_cpu else dev)
            return True
        if kind == "segformer":
            dev = key[2] if len(key) > 2 else "cuda"
            obj[1].to("cpu" if to_cpu else dev)
            return True
        if kind == "depth":
            import torch
            dev = key[1] if len(key) > 1 else "cuda"
            obj.model.to("cpu" if to_cpu else dev)
            obj.device = torch.device("cpu" if to_cpu else ("cuda:0" if dev == "cuda" else "cpu"))
            return True
    except Exception:
        return False
    return False


def get(key, loader):
    """The cached object for `key`, promoting from RAM or loading with `loader()` if KEEP."""
    if not KEEP:
        return loader()
    with _lock:
        if key in _cache:
            return _cache[key]
        if key in _ram_cache:
            obj = _ram_cache.pop(key)
            if _move_cached(key, obj, to_cpu=False):
                _cache[key] = obj
                return obj
        _cache[key] = loader()
        return _cache[key]


def drop(key) -> None:
    with _lock:
        _cache.pop(key, None)
        _ram_cache.pop(key, None)


def _trim_ram_cache() -> None:
    avail = _free_ram_bytes()
    while _ram_cache and avail is not None and avail < _MIN_FREE_RAM_BYTES:
        _, evicted = _ram_cache.popitem(last=False)
        del evicted
        gc.collect()
        avail = _free_ram_bytes()


def drop_except(keep) -> int:
    """Demote (to CPU RAM) or release every cached GPU model whose key fails `keep(key)`."""
    with _lock:
        gone = [k for k in _cache if not keep(k)]
        for k in gone:
            obj = _cache.pop(k)
            avail = _free_ram_bytes()
            if KEEP and (avail is None or avail >= _MIN_FREE_RAM_BYTES) and _move_cached(k, obj, to_cpu=True):
                _ram_cache[k] = obj
                _ram_cache.move_to_end(k)
            else:
                del obj
        _trim_ram_cache()
    if gone:
        gc.collect()
        try:
            import torch
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:
            pass
    return len(gone)


def clear() -> int:
    """Release every cached model across GPU and RAM tiers. Returns how many."""
    with _lock:
        n = len(_cache) + len(_ram_cache)
        _cache.clear()
        _ram_cache.clear()
    gc.collect()
    try:
        import torch
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:
        pass
    return n


def loaded() -> list[str]:
    with _lock:
        return [k if isinstance(k, str) else ":".join(map(str, k)) for k in _cache]


def warm_loaded() -> list[str]:
    with _lock:
        return [k if isinstance(k, str) else ":".join(map(str, k)) for k in _ram_cache]


def check_cancel() -> None:
    if CANCEL.is_set():
        raise Cancelled()


def cancel_callback(pipe, step, timestep, callback_kwargs):
    """diffusers callback_on_step_end: ask the pipeline to stop after this step."""
    if CANCEL.is_set():
        pipe._interrupt = True
    return callback_kwargs
