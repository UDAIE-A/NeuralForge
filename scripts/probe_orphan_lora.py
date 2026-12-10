"""Can a v1-era LoRA adapter be applied to a v2 model?

Shape compatibility is not the same as working compatibility. These adapters were
trained on bases carrying a version-1 tokenizer (vocab 7385). The v2 models use vocab
8000. LoRA touches only the projections, not the embedding table, so the TENSORS are
the right shape and will load without error - but the base representations they were
fitted against no longer exist, because every token id means something different under
a different vocabulary.

So the shapes will load and the behaviour has to be measured. This applies one adapter
to medium186_v2b and scores it on (a) the instruction format it was trained for and
(b) plain chat, with the untouched base alongside for comparison.

Pass --apply to actually write a merged checkpoint. Without it, nothing is saved.
"""
from __future__ import annotations

import argparse
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(errors="replace")

import torch

from neuralforge.core import NeuralForge
from neuralforge.chat import CHAT_PROMPT_TMPL, decode_reply
from neuralforge.learning.lora import inject_lora, count_lora_params, freeze_base

PROBES = [
    "What is the capital of France?",
    "hello",
    "Tell me a joke.",
    "What is 2 + 2?",
]


def build_base(path, device):
    ck = torch.load(path, map_location="cpu", weights_only=False)
    cfg = ck["config"]
    cfg.device = str(device)
    tok = ck["tokenizer_obj"]
    m = NeuralForge(cfg)
    m.load_state_dict(ck["model_state_dict"])
    m.to(device).eval()
    return m, tok, cfg, ck


def chat(m, tok, device, q, mt=36):
    ids = tok.encode(CHAT_PROMPT_TMPL.format(prompt=q), add_special_tokens=False)
    x = torch.tensor([ids], dtype=torch.long, device=device)
    with torch.no_grad():
        out = m.generate(x, max_new_tokens=mt, temperature=0.0, top_k=None,
                         top_p=None, repetition_penalty=1.05,
                         eos_id=getattr(tok, "eos_id", None))
    return decode_reply(tok, ids, out[0].tolist(), stop_at_blank_line=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--base", default="checkpoints/medium186_v2b.pt")
    ap.add_argument("--adapter", default="checkpoints/lora_qa.pt")
    ap.add_argument("--apply", action="store_true",
                    help="write the merged checkpoint (off by default)")
    ap.add_argument("--out", default="checkpoints/v2_with_lora_qa.pt")
    a = ap.parse_args()
    device = torch.device("cuda")

    ad = torch.load(a.adapter, map_location="cpu", weights_only=False)
    print("=" * 70)
    print(f"adapter: {os.path.basename(a.adapter)}  rank={ad['config']['rank']} "
          f"step={ad.get('step')} val_loss={ad.get('val_loss')}")
    print(f"base   : {os.path.basename(a.base)}")
    print("=" * 70)

    m, tok, cfg, ck = build_base(a.base, device)
    print("\n--- untouched v2 base ---")
    before = {q: chat(m, tok, device, q) for q in PROBES}
    for q in PROBES:
        print(f"  U: {q}\n  A: {before[q][:70]!r}")

    state = ad["adapter_state"]
    print(f"\n--- injecting adapter ({len(state)} tensors) ---")
    inject_lora(m, rank=ad["config"]["rank"], alpha=ad["config"].get("alpha", 32.0))
    m.to(device)
    freeze_base(m)
    n_lora, n_tot = count_lora_params(m)
    print(f"  trainable {n_lora/1e6:.2f}M / {n_tot/1e6:.1f}M ({100*n_lora/n_tot:.2f}%)")

    # Map adapter tensors onto the injected modules by name.
    loaded = missing = 0
    mod_by_name = dict(m.named_modules())
    for k, v in state.items():
        name = k.rsplit(".lora_", 1)[0]
        mod = mod_by_name.get(name)
        if mod is None or not hasattr(mod, "lora_A"):
            missing += 1
            continue
        tgt = getattr(mod, "lora_A" if k.endswith("lora_A.weight") else "lora_B")
        if tuple(tgt.weight.shape) != tuple(v.shape):
            missing += 1
            continue
        with torch.no_grad():
            tgt.weight.copy_(v.to(tgt.weight.device, tgt.weight.dtype))
        loaded += 1
    print(f"  loaded {loaded}/{len(state)} adapter tensors, {missing} skipped")
    if not loaded:
        print("  nothing loaded - shapes do not match this base")
        return 1

    print("\n--- v2 base + adapter ---")
    for q in PROBES:
        r = chat(m, tok, device, q)
        mark = "  (unchanged)" if r == before[q] else "  <-- changed"
        print(f"  U: {q}\n  A: {r[:70]!r}{mark}")

    changed = sum(1 for q in PROBES if chat(m, tok, device, q) != before[q])
    print(f"\n  {changed}/{len(PROBES)} replies differ from the untouched base")
    if changed == 0:
        print("  verdict  NO EFFECT - the adapter does not transfer across tokenizers.")
    else:
        print("  verdict  replies changed. Read them: changed is not the same as better.")

    if a.apply:
        from neuralforge.learning.lora import merge_lora
        n = merge_lora(m)
        torch.save({"config": cfg, "tokenizer_obj": tok,
                    "model_state_dict": m.state_dict(),
                    "meta": {"base": os.path.basename(a.base),
                             "adapter": os.path.basename(a.adapter),
                             "lora_layers_merged": n}}, a.out)
        print(f"\n  saved {a.out} ({n} layers merged)")
    return 0


if __name__ == "__main__":
    sys.exit(main())