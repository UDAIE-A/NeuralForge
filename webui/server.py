#!/usr/bin/env python3
"""
NeuralForge Studio - FastAPI backend.

Serves a single-page UI with a ChatGPT-style chat on one side and a training
admin panel on the other, with live metrics over WebSocket.

Run:
    python -m webui.server
    # then open http://127.0.0.1:8000
"""

import os
import sys
import glob
import json
import queue
import pickle
import asyncio
import copy
import threading
from typing import Optional

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from webui.image_api import router as image_router, OUT as IMAGE_OUT, LORA_DIR as IMAGE_LORA
from webui.inspect_api import router as inspect_router
from webui.remove_api import router as remove_router

from neuralforge.core import NeuralForge, ModelConfig, resolve_dtype
from neuralforge.tokenizer import BPETokenizer
from neuralforge.tokenizer.char_tokenizer import CharTokenizer
from neuralforge.training import Trainer, create_dataloaders
from neuralforge.training.data import read_text_input
from neuralforge.training.trainer import get_gpu_stats
from neuralforge.learning import OnlineLearner
from neuralforge.chat import (
    CHAT_PROMPT_TMPL, clean_chat_reply, uses_legacy_tokenizer,
)

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
STATIC = os.path.join(os.path.dirname(os.path.abspath(__file__)), "static")

app = FastAPI(title="NeuralForge Studio")
app.include_router(image_router)
app.include_router(inspect_router)
app.include_router(remove_router)

# ----------------------------------------------------------------------------
# Shared training state (updated by the training thread, read by the metrics WS)
# ----------------------------------------------------------------------------
TRAIN = {
    "running": False,
    "status": "idle",
    "error": None,
    "params": {},
    "epoch": 0, "num_epochs": 0,
    "batch": 0, "total_batches": 0,
    "global_step": 0,
    "loss": None, "lr": None, "tokens_per_sec": 0,
    "eta": 0, "elapsed": 0,
    "best_val_loss": None,
}
TRAIN_LOCK = threading.Lock()
STOP_FLAG = {"stop": False}
TRAIN_THREAD: Optional[threading.Thread] = None

# Cache of loaded inference models: path -> (model, tokenizer)
MODEL_CACHE = {}

MODEL_LOCK = threading.Lock()

# ----------------------------------------------------------------------------
# Live learning state (one OnlineLearner per checkpoint, reusing the cached
# inference model so subsequent generations reflect what was just taught).
# ----------------------------------------------------------------------------
LEARN = {
    "lock": threading.Lock(),
    "learners": {},   # ckpt_rel -> OnlineLearner
    "status": {
        "loaded": False, "model": None,
        "interactions": 0, "total_steps": 0,
        "last_loss_before": None, "last_loss_after": None, "last_type": None,
    },
}


def get_learner(ckpt_rel: str, lr: float = 3e-5, steps: int = 6):
    """Return (creating if needed) the OnlineLearner for a checkpoint."""
    learner = None
    with LEARN["lock"]:
        learner = LEARN["learners"].get(ckpt_rel)
    if learner is None:
        # dtype="auto" -> fp32. This model is about to receive gradient steps through an
        # AdamW optimiser, so it must not share the half-precision chat copy.
        model, tokenizer = load_model_for_inference(ckpt_rel, dtype="auto")
        ckpt_path = os.path.join(ROOT, ckpt_rel)
        checkpoint = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        config = checkpoint["config"]
        config.device = "cuda"
        learner = OnlineLearner(model, tokenizer, config, lr=lr, device="cuda", steps=steps)
        with LEARN["lock"]:
            LEARN["learners"][ckpt_rel] = learner
    return learner


def _record_learn_status(learner: OnlineLearner, result: dict, ckpt_rel: str):
    with LEARN["lock"]:
        LEARN["status"].update({
            "loaded": True, "model": ckpt_rel,
            "interactions": learner.stats["interactions"],
            "total_steps": learner.stats["total_steps"],
            "last_loss_before": learner.stats["last_loss_before"],
            "last_loss_after": learner.stats["last_loss_after"],
            "last_type": result.get("type"),
        })


# ----------------------------------------------------------------------------
# Helpers
# ----------------------------------------------------------------------------
def list_checkpoints():
    """Find .pt checkpoints under checkpoints/ and runs/."""
    found = []
    for base in ("checkpoints", "runs"):
        for p in glob.glob(os.path.join(ROOT, base, "**", "*.pt"), recursive=True):
            # a folder with config.json is a downloaded HF model (e.g. segformer-clothes ships
            # optimizer.pt / scheduler.pt) - not something the chat can load
            if os.path.exists(os.path.join(os.path.dirname(p), "config.json")):
                continue
            rel = os.path.relpath(p, ROOT).replace("\\", "/")
            found.append({
                "path": rel,
                "name": rel,
                "size_mb": round(os.path.getsize(p) / 1024 / 1024, 1),
                "mtime": os.path.getmtime(p),
            })
    found.sort(key=lambda d: d["mtime"], reverse=True)
    return found


def list_datafiles():
    files = []
    for p in sorted(glob.glob(os.path.join(ROOT, "data", "*.txt"))):
        rel = os.path.relpath(p, ROOT).replace("\\", "/")
        files.append({"path": rel, "name": os.path.basename(p),
                      "size_kb": round(os.path.getsize(p) / 1024)})
    return files


def resolve_data_selection(selection):
    """Resolve one or more UI-selected data files to absolute paths."""
    if isinstance(selection, list):
        return [os.path.join(ROOT, rel) for rel in selection]
    return os.path.join(ROOT, selection)


def load_tokenizer(path):
    with open(path, "rb") as f:
        data = pickle.load(f)
    if "char_to_id" in data:
        return CharTokenizer.load(path)
    return BPETokenizer.load(path)


def load_resume_artifacts(resume_path):
    """Load config + tokenizer from a saved checkpoint for continuation."""
    checkpoint = torch.load(resume_path, map_location="cpu", weights_only=False)
    config = checkpoint["config"]
    if checkpoint.get("tokenizer_obj") is not None:
        tokenizer = checkpoint["tokenizer_obj"]
    else:
        tok_path = os.path.join(os.path.dirname(resume_path), "tokenizer.pkl")
        if not os.path.exists(tok_path):
            raise FileNotFoundError("tokenizer.pkl not found next to resume checkpoint")
        tokenizer = load_tokenizer(tok_path)
    return config, tokenizer


def load_model_for_inference(ckpt_rel, dtype="fp16", kv_dtype=None):
    """Load (and cache) a model + tokenizer for a checkpoint.

    `dtype` is the weight precision. It is part of the cache key because the same
    checkpoint legitimately gets loaded at two precisions in this process: chat wants
    fp16 to halve VRAM, but online teaching runs AdamW gradient steps and MUST stay
    fp32 - fp16 master weights and fp16 optimizer state diverge on the first few steps.
    """
    with MODEL_LOCK:
        key = (ckpt_rel, dtype, kv_dtype)
        if key in MODEL_CACHE:
            return MODEL_CACHE[key]

        ckpt_path = os.path.join(ROOT, ckpt_rel)
        if not os.path.exists(ckpt_path):
            raise FileNotFoundError(f"Checkpoint not found: {ckpt_rel}")

        device = torch.device("cuda")
        # CPU-side load: with map_location=device the fp32 state dict lands on the GPU
        # and is then joined by the built model, doubling peak VRAM during startup.
        checkpoint = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        config = copy.copy(checkpoint["config"])
        config.device = "cuda"
        # Normalise to None ("no cast") rather than parking the literal string "auto"
        # on the config, so what the attention layers read is what actually applies.
        _wdt = resolve_dtype(dtype)
        if kv_dtype is not None:
            config.kv_dtype = kv_dtype
        else:
            config.kv_dtype = None if _wdt is None else str(_wdt).replace("torch.", "")

        # Published models embed the tokenizer; otherwise look beside the file.
        if checkpoint.get("tokenizer_obj") is not None:
            tokenizer = checkpoint["tokenizer_obj"]
        else:
            tok_path = os.path.join(os.path.dirname(ckpt_path), "tokenizer.pkl")
            if not os.path.exists(tok_path):
                raise FileNotFoundError("tokenizer.pkl not found next to checkpoint")
            tokenizer = load_tokenizer(tok_path)

        model = NeuralForge(config)
        model.load_state_dict(checkpoint["model_state_dict"])
        model.to(device=device, dtype=_wdt).eval()

        MODEL_CACHE[key] = (model, tokenizer)
        return model, tokenizer


def _reset_train_state(params, num_epochs):
    with TRAIN_LOCK:
        TRAIN.update({
            "running": True, "status": "starting", "error": None, "params": params,
            "epoch": 0, "num_epochs": num_epochs, "batch": 0, "total_batches": 0,
            "global_step": 0, "loss": None, "lr": None, "tokens_per_sec": 0,
            "eta": 0, "elapsed": 0, "best_val_loss": None,
        })


def _metrics_cb(m):
    with TRAIN_LOCK:
        TRAIN.update({
            "status": "training",
            "epoch": m["epoch"], "num_epochs": m["num_epochs"],
            "batch": m["batch"], "total_batches": m["total_batches"],
            "global_step": m["global_step"],
            "loss": round(m["loss"], 4), "lr": m["lr"],
            "tokens_per_sec": int(m["tokens_per_sec"]),
            "eta": m["eta"], "elapsed": m["elapsed"],
        })


def _training_worker(params):
    """Runs in a background thread."""
    try:
        STOP_FLAG["stop"] = False
        num_epochs = int(params["epochs"])
        _reset_train_state(params, num_epochs)

        data_input = resolve_data_selection(params["data"])
        text = read_text_input(data_input)

        ckpt_dir = os.path.join(ROOT, params.get("checkpoint_dir", "checkpoints"))
        os.makedirs(ckpt_dir, exist_ok=True)

        resume_rel = (params.get("resume") or "").strip()
        if resume_rel:
            with TRAIN_LOCK:
                TRAIN["status"] = "loading checkpoint"
            resume_path = os.path.join(ROOT, resume_rel)
            config, tokenizer = load_resume_artifacts(resume_path)
            config.device = "cuda"
        else:
            # Tokenizer
            with TRAIN_LOCK:
                TRAIN["status"] = "building tokenizer"
            # Both tokenizers see the FULL corpus. BPE training used to be
            # capped at a 4M-char sample because it was too slow otherwise;
            # collapsing identical pieces into a frequency table removed that
            # cost, and sampling meant rare-but-real tokens fell out of the
            # vocab and became <unk> in the training data.
            if params.get("char"):
                tokenizer = CharTokenizer()
                tokenizer.train(text)
            else:
                tokenizer = BPETokenizer()
                tokenizer.train(text, vocab_size=int(params.get("vocab_size", 8000)))

            # Config + model
            config = ModelConfig.from_preset(params["preset"])
            config.max_seq_len = int(params["seq_len"])
            config.batch_size = int(params["batch_size"])
            config.learning_rate = float(params["lr"])
            config.vocab_size = len(tokenizer)
            config.device = "cuda"

        tokenizer.save(os.path.join(ckpt_dir, "tokenizer.pkl"))

        with TRAIN_LOCK:
            TRAIN["status"] = "building model"
        model = NeuralForge(config)

        train_loader, val_loader = create_dataloaders(
            data_input, None, tokenizer,
            seq_len=config.max_seq_len, batch_size=config.batch_size,
            num_workers=0,  # threads + Windows: keep it single-process
        )

        model_name = params.get("name") or params["preset"]
        trainer = Trainer(
            model=model, config=config,
            train_loader=train_loader, val_loader=val_loader,
            checkpoint_dir=ckpt_dir,
            compile_model=False,  # avoid compile latency inside the server
            metrics_callback=_metrics_cb,
            should_stop=lambda: STOP_FLAG["stop"],
            model_name=model_name,
            tokenizer=tokenizer,
        )
        if resume_rel:
            trainer.load_checkpoint(resume_path)
        trainer.train(num_epochs=num_epochs)

        with TRAIN_LOCK:
            TRAIN["running"] = False
            TRAIN["status"] = "stopped" if STOP_FLAG["stop"] else "complete"
            TRAIN["best_val_loss"] = (
                round(trainer.best_val_loss, 4)
                if trainer.best_val_loss != float("inf") else None
            )
        # New checkpoints exist - drop inference cache so they show up fresh.
        with MODEL_LOCK:
            MODEL_CACHE.clear()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception as e:  # noqa
        import traceback
        traceback.print_exc()
        with TRAIN_LOCK:
            TRAIN["running"] = False
            TRAIN["status"] = "error"
            TRAIN["error"] = str(e)


# ----------------------------------------------------------------------------
# REST endpoints
# ----------------------------------------------------------------------------
# The pages change with the API; a tab restored from cache keeps sending requests the server
# no longer expects (an old Image Studio asked for FLUX before it was downloaded).
NO_CACHE = {"Cache-Control": "no-cache, must-revalidate"}


@app.get("/")
def index():
    return FileResponse(os.path.join(STATIC, "index.html"), headers=NO_CACHE)


@app.get("/image")
def image_studio():
    return FileResponse(os.path.join(STATIC, "image.html"), headers=NO_CACHE)


@app.get("/api/info")
def info():
    gpu = {}
    if torch.cuda.is_available():
        props = torch.cuda.get_device_properties(0)
        gpu = {"name": props.name, "total_gb": round(props.total_memory / 1024**3, 1)}
    return {
        "cuda": torch.cuda.is_available(),
        "gpu": gpu,
        "presets": ["tiny", "small", "base", "large", "xl", "xxl"],
        "checkpoints": list_checkpoints(),
        "datafiles": list_datafiles(),
        "preset_configs": get_preset_configs(),
    }


def get_preset_configs():
    """Return preset configurations for UI form population."""
    configs = {
        "tiny": {"seq_len": 512, "epochs": 30, "batch_size": 16},
        "small": {"seq_len": 1024, "epochs": 30, "batch_size": 24},
        "base": {"seq_len": 2048, "epochs": 20, "batch_size": 16},
        "large": {"seq_len": 2048, "epochs": 15, "batch_size": 12},
        "xl": {"seq_len": 4096, "epochs": 10, "batch_size": 8},
        "xxl": {"seq_len": 4096, "epochs": 8, "batch_size": 4},
    }
    return configs


@app.get("/api/presets")
def get_presets():
    """Get all preset configurations."""
    return get_preset_configs()


@app.get("/api/checkpoints")
def checkpoints():
    return list_checkpoints()


@app.post("/api/train/start")
async def train_start(req: dict):
    global TRAIN_THREAD
    with TRAIN_LOCK:
        already_running = TRAIN["running"]
    if already_running:
        return JSONResponse({"ok": False, "error": "Training already running"}, status_code=409)
    if not torch.cuda.is_available():
        return JSONResponse({"ok": False, "error": "CUDA not available"}, status_code=400)
    required = ["preset", "data", "epochs", "seq_len", "batch_size", "lr"]
    for r in required:
        if r not in req:
            return JSONResponse({"ok": False, "error": f"Missing field: {r}"}, status_code=400)
    TRAIN_THREAD = threading.Thread(target=_training_worker, args=(req,), daemon=True)
    TRAIN_THREAD.start()
    return {"ok": True}


@app.post("/api/train/stop")
def train_stop():
    if not TRAIN["running"]:
        return {"ok": False, "error": "No training running"}
    STOP_FLAG["stop"] = True
    return {"ok": True}


# ----------------------------------------------------------------------------
# Live learning endpoints (human-in-the-loop online fine-tuning)
# ----------------------------------------------------------------------------
@app.post("/api/learn/teach")
async def learn_teach(req: dict):
    """Apply one piece of human feedback as a few live gradient steps."""
    ckpt = req.get("checkpoint")
    if not ckpt:
        return JSONResponse({"ok": False, "error": "No model selected"}, status_code=400)
    prompt = req.get("prompt", "")
    response = req.get("response", "")
    ftype = req.get("feedback_type", "approve")  # approve | reject | demonstrate
    preferred = (req.get("preferred") or "").strip() or None
    try:
        learner = get_learner(
            ckpt, lr=float(req.get("lr", 3e-5)), steps=int(req.get("steps", 6))
        )
    except Exception as e:
        return JSONResponse({"ok": False, "error": str(e)}, status_code=400)
    try:
        if ftype == "reject":
            result = learner.reject(prompt, response, preferred=preferred)
        elif ftype == "demonstrate":
            result = learner.teach(prompt, preferred or response)
        else:
            result = learner.approve(prompt, response)
    except Exception as e:
        return JSONResponse({"ok": False, "error": str(e)}, status_code=500)
    _record_learn_status(learner, result, ckpt)
    return {"ok": True, "result": result}


@app.get("/api/learn/status")
def learn_status():
    with LEARN["lock"]:
        return dict(LEARN["status"])


@app.post("/api/learn/save")
async def learn_save(req: dict):
    """Persist the learned weights so they survive a restart."""
    ckpt = req.get("checkpoint")
    if not ckpt:
        return JSONResponse({"ok": False, "error": "No model selected"}, status_code=400)
    path = req.get("path") or os.path.join(ROOT, "checkpoints", "learned.pt")
    try:
        learner = get_learner(ckpt)
        saved = learner.save(path)
    except Exception as e:
        return JSONResponse({"ok": False, "error": str(e)}, status_code=400)
    # Refresh the inference cache so the saved copy is discoverable.
    with MODEL_LOCK:
        MODEL_CACHE.clear()
    return {"ok": True, "path": saved}


@app.post("/api/learn/export")
async def learn_export(req: dict):
    """Export all taught examples to a plain-text corpus for offline training."""
    ckpt = req.get("checkpoint")
    if not ckpt:
        return JSONResponse({"ok": False, "error": "No model selected"}, status_code=400)
    path = req.get("path") or os.path.join(ROOT, "data", "learned_interactions.txt")
    try:
        learner = get_learner(ckpt)
        out = learner.export_corpus(path)
    except Exception as e:
        return JSONResponse({"ok": False, "error": str(e)}, status_code=400)
    return {"ok": True, "path": out}


@app.get("/api/train/status")
def train_status():
    with TRAIN_LOCK:
        return dict(TRAIN)


# ----------------------------------------------------------------------------
# WebSockets
# ----------------------------------------------------------------------------
@app.websocket("/ws/metrics")
async def ws_metrics(ws: WebSocket):
    await ws.accept()
    try:
        while True:
            gpu = get_gpu_stats()
            with TRAIN_LOCK:
                payload = dict(TRAIN)
            payload["gpu"] = gpu
            await ws.send_text(json.dumps(payload))
            await asyncio.sleep(0.4)
    except (WebSocketDisconnect, RuntimeError):
        return


@app.websocket("/ws/chat")
async def ws_chat(ws: WebSocket):
    await ws.accept()
    loop = asyncio.get_event_loop()
    try:
        while True:
            raw = await ws.receive_text()
            req = json.loads(raw)
            ckpt = req.get("checkpoint")
            prompt = req.get("prompt", "")
            opts = {
                "max_new_tokens": int(req.get("max_tokens", 200)),
                "temperature": float(req.get("temperature", 0.8)),
                "top_k": (int(req["top_k"]) if req.get("top_k") else None),
                "top_p": (float(req["top_p"]) if req.get("top_p") else None),
                "repetition_penalty": float(req.get("repetition_penalty", 1.0)),
            }
            # Chat is generation-only, so it runs half precision. The learner path
            # asks for "auto" (fp32) explicitly - it is taking gradient steps.
            dtype = req.get("dtype") or "fp16"
            if not ckpt:
                await ws.send_text(json.dumps({"type": "error", "message": "No model selected"}))
                continue
            try:
                model, tokenizer = load_model_for_inference(ckpt, dtype=dtype)
            except Exception as e:
                await ws.send_text(json.dumps({"type": "error", "message": str(e)}))
                continue

            await ws.send_text(json.dumps({"type": "start"}))

            # Run generation in a thread; stream decoded deltas via a queue.
            q: "queue.Queue" = queue.Queue()

            def worker():
                try:
                    eos = getattr(tokenizer, "eos_id", None)
                    legacy = uses_legacy_tokenizer(tokenizer)
                    chat_prompt = CHAT_PROMPT_TMPL.format(prompt=prompt)
                    ids = tokenizer.encode(chat_prompt, add_special_tokens=False)
                    x = torch.tensor([ids], dtype=torch.long, device="cuda")
                    gen_ids = []
                    prev_text = ""
                    for tok in model.generate_stream(x, eos_id=eos, **opts):
                        gen_ids.append(tok)
                        text, next_turn = clean_chat_reply(
                            tokenizer.decode(gen_ids), legacy=legacy)
                        if len(text) >= len(prev_text):
                            delta = text[len(prev_text):]
                            prev_text = text
                            if delta:
                                q.put(("delta", delta))
                        if next_turn:
                            break
                    q.put(("done", None))
                except Exception as e:  # noqa
                    q.put(("error", str(e)))

            threading.Thread(target=worker, daemon=True).start()

            while True:
                kind, val = await loop.run_in_executor(None, q.get)
                if kind == "delta":
                    await ws.send_text(json.dumps({"type": "token", "text": val}))
                elif kind == "done":
                    await ws.send_text(json.dumps({"type": "done"}))
                    break
                else:
                    await ws.send_text(json.dumps({"type": "error", "message": val}))
                    break
    except (WebSocketDisconnect, RuntimeError):
        return


# Serve static assets (if any are added later)
if os.path.isdir(STATIC):
    app.mount("/static", StaticFiles(directory=STATIC), name="static")
# Image Studio results and LoRA samples/crops
IMAGE_OUT.mkdir(parents=True, exist_ok=True)
IMAGE_LORA.mkdir(parents=True, exist_ok=True)
app.mount("/outputs", StaticFiles(directory=str(IMAGE_OUT)), name="outputs")
app.mount("/lora", StaticFiles(directory=str(IMAGE_LORA)), name="lora")


if __name__ == "__main__":
    import argparse

    import uvicorn

    # The port is a flag so a second Studio can run beside the first. It has to be: the Studio
    # holds a GPU-resident worker, so testing a change to it on the live port would mean killing
    # a running job, and "restart the server and see" is the slowest possible way to check a
    # route. --no-banner also keeps the port honest when it is not 8000.
    ap = argparse.ArgumentParser(description="NeuralForge Studio")
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--host", default="127.0.0.1")
    args = ap.parse_args()

    print(f"\n  NeuralForge Studio -> http://{args.host}:{args.port}\n")
    uvicorn.run(app, host=args.host, port=args.port, log_level="warning")
