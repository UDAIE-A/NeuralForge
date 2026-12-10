"""Step 4 test: does LoRA teaching generalize on the retrained base?

teach_heldout.py measured 6/6 taught, 0/6 held-out on the OLD checkpoints, returning a
confidently wrong taught answer. That was attributed to the base model being unable to
do in-context learning at all.

The retrained base (medium186_v2b) changed the picture in two measurable ways:
  * factual recall 0/6 -> 3/6
  * tokenizer v1 -> v2, so chat turns are visible in the token stream

in-context learning is still 0, so the strong prediction is that teaching still
memorizes. This tests it rather than assuming.

    python scripts/teach_eval.py --checkpoint checkpoints/medium186_v2b.pt
"""
from __future__ import annotations

import argparse
import gc
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(errors="replace")

import torch

from neuralforge.core import NeuralForge
from neuralforge.chat import CHAT_PROMPT_TMPL, decode_reply
from neuralforge.learning import OnlineLearner
from neuralforge.learning.lora import merge_lora

TAUGHT = [("France", "Paris"), ("Japan", "Tokyo"), ("Italy", "Rome"),
          ("Egypt", "Cairo"), ("Canada", "Ottawa"), ("Greece", "Athens")]
HELD_OUT = [("Spain", "Madrid"), ("Germany", "Berlin"), ("Kenya", "Nairobi"),
            ("Peru", "Lima"), ("Norway", "Oslo"), ("Cuba", "Havana")]

REGRESSION = ["hello", "Tell me a short story about a cat.", "The old man sat by the"]


def build(path, device, rank, lr, replay=None):
    ck = torch.load(path, map_location="cpu", weights_only=False)
    cfg = ck["config"]
    cfg.device = str(device)
    tok = ck["tokenizer_obj"]
    m = NeuralForge(cfg)
    m.load_state_dict(ck["model_state_dict"])
    m.to(device).eval()
    lrn = OnlineLearner(m, tok, cfg, lr=lr, device=str(device), steps=6,
                        eos_id=getattr(tok, "eos_id", 2), lora_rank=rank,
                        replay_text=replay)
    return m, tok, cfg, lrn


def ask(m, tok, device, q, mt=40, temp=0.0):
    ids = tok.encode(CHAT_PROMPT_TMPL.format(prompt=q), add_special_tokens=False)
    x = torch.tensor([ids], dtype=torch.long, device=device)
    with torch.no_grad():
        out = m.generate(x, max_new_tokens=mt, temperature=temp,
                         top_k=None if temp == 0 else 40,
                         top_p=None if temp == 0 else 0.9,
                         repetition_penalty=1.05,
                         eos_id=getattr(tok, "eos_id", None))
    return decode_reply(tok, ids, out[0].tolist())


def prose_ratio(m, tok, device, p, n=40):
    ids = tok.encode(p, add_special_tokens=False)
    x = torch.tensor([ids], dtype=torch.long, device=device)
    with torch.no_grad():
        out = m.generate(x, max_new_tokens=n, temperature=0.0, top_k=None,
                         top_p=None, repetition_penalty=1.0,
                         eos_id=getattr(tok, "eos_id", None))
    w = tok.decode(out[0].tolist()[len(ids):]).split()
    return len(set(w)) / max(1, len(w))


def score(m, tok, device, items, label):
    hits = 0
    print(f"\n  {label}")
    for c, cap in items:
        r = ask(m, tok, device, f"What is the capital of {c}?")
        ok = cap.lower() in r.lower()
        hits += ok
        print(f"    [{'HIT ' if ok else 'miss'}] {c:<8} want {cap:<9} got {r[:52]!r}")
    return hits, len(items)


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--checkpoint", default="checkpoints/medium186_v2b.pt")
    ap.add_argument("--rank", type=int, default=16)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--epochs", type=int, default=120)
    ap.add_argument("--replay", default=None)
    ap.add_argument("--save", default=None)
    a = ap.parse_args()
    device = torch.device("cuda")

    m, tok, cfg, lrn = build(a.checkpoint, device, a.rank, a.lr, a.replay)
    print("=" * 74)
    print(f"{os.path.basename(a.checkpoint)}   tokenizer v{getattr(tok,'version',1)}")
    print(f"lora rank {a.rank}, lr {a.lr}, {a.epochs} epochs, "
          f"replay {'on' if a.replay else 'off'}")
    print("=" * 74)

    print("\n--- BEFORE ---")
    t0, n0 = score(m, tok, device, TAUGHT, "taught set")
    h0, nh = score(m, tok, device, HELD_OUT, "held-out set")
    before_prose = {q: prose_ratio(m, tok, device, q) for q in REGRESSION}
    for q in REGRESSION:
        print(f"    prose {q!r} unique-ratio {before_prose[q]:.2f}")

    res = lrn.teach_many(
        [(CHAT_PROMPT_TMPL.format(prompt=f"What is the capital of {c}?"),
          f" The capital of {c} is {cap}.") for c, cap in TAUGHT],
        epochs=a.epochs, batch_size=3, shuffle=True)
    print(f"\n--- taught in one joint run ---")
    print(f"  steps {res['steps']}, loss {res['loss_before']:.3f} -> {res['loss_after']:.3f}")

    print("\n--- AFTER ---")
    t1, _ = score(m, tok, device, TAUGHT, "taught set (memorization)")
    h1, _ = score(m, tok, device, HELD_OUT, "held-out set (GENERALIZATION)")
    for q in REGRESSION:
        after = prose_ratio(m, tok, device, q)
        delta = after - before_prose[q]
        flag = "  <-- damaged" if delta < -0.15 else ""
        print(f"    prose {q!r} {before_prose[q]:.2f} -> {after:.2f}{flag}")

    print("\n" + "=" * 74)
    print(f"taught   : {t0}/{n0} -> {t1}/{n0}")
    print(f"held-out : {h0}/{nh} -> {h1}/{nh}")
    if h1 == 0:
        print("verdict  : STILL NO GENERALIZATION. The retrain did not change this.")
        print("           Teaching builds a lookup table, and a wrong entry comes back")
        print("           confidently - which is worse than 'I don't know.'")
    elif h1 >= 3:
        print("verdict  : GENERALIZING. The retrain unlocked gradient teaching.")
    else:
        print(f"verdict  : partial ({h1}/{nh}); inspect the per-item detail above.")

    if a.save:
        # merge_lora mutates in place and returns a layer COUNT, not the model.
        n_merged = merge_lora(m) if a.rank else 0
        torch.save({"config": cfg, "tokenizer_obj": tok,
                    "model_state_dict": m.state_dict(),
                    "meta": {"taught": len(TAUGHT), "lora_rank": a.rank,
                             "lora_layers_merged": n_merged,
                             "held_out_hits": h1, "held_out_total": nh}}, a.save)
        print(f"saved {a.save}  ({n_merged} LoRA layers merged)")

    del m
    gc.collect()
    torch.cuda.empty_cache()


if __name__ == "__main__":
    main()