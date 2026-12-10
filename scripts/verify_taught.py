"""Verify the saved narrow-domain checkpoint end to end.

A --save that writes a file is not proof it works: a checkpoint that loads but
answers differently from the in-memory model means the save silently dropped the
adapter. This reloads from disk and re-asks, comparing against the numbers the
teaching run reported.
"""
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(errors="replace")

import torch

from neuralforge.core import NeuralForge
from neuralforge.chat import CHAT_PROMPT_TMPL, decode_reply
from scripts.teach_domain import load_skill, split_pairs  # noqa: E402

CK = "checkpoints/medium186_capitals.pt"

ck = torch.load(CK, map_location="cpu", weights_only=False)
cfg = ck["config"]
cfg.device = "cuda"
tok = ck["tokenizer_obj"]
m = NeuralForge(cfg)
m.load_state_dict(ck["model_state_dict"])
m.to("cuda", dtype=torch.float16).eval()

meta = ck.get("meta") or {}
print("=" * 70)
print(f"reloaded {os.path.basename(CK)}")
print(f"  params     : {m.count_parameters():,}")
print(f"  tokenizer  : v{getattr(tok, 'version', 1)}")
print(f"  meta       : {meta}")
print("=" * 70)

pairs = load_skill("data/skills/country_capital.json")
taught, held = split_pairs(pairs, 0.25)


def ask(q):
    ids = tok.encode(CHAT_PROMPT_TMPL.format(prompt=q), add_special_tokens=False)
    x = torch.tensor([ids], dtype=torch.long, device="cuda")
    with torch.no_grad():
        out = m.generate(x, max_new_tokens=40, temperature=0.0, top_k=None,
                         top_p=None, repetition_penalty=1.05,
                         eos_id=getattr(tok, "eos_id", None))
    # stop_at_blank_line is required, not cosmetic: this checkpoint was taught answers
    # ending in "\n\n" and does emit it, but generation continues past that point, so
    # without the cut the reply reads 'The capital of France is Paris.\n\nons: The
    # capital of France'.
    return decode_reply(tok, ids, out[0].tolist(), stop_at_blank_line=True)


def score(items, label):
    n = ok = 0
    for q, a in items:
        r = ask(q)
        good = a.rstrip(".").lower() in r.lower()
        n += 1
        ok += good
    print(f"  {label:<34} {ok}/{n} = {100.0*ok/n:.1f}%")
    return ok, n


t_ok, t_n = score(taught, "taught set (from disk)")
h_ok, h_n = score(held, "held-out set (from disk)")

print(f"\n  teaching run reported : taught {meta.get('taught_pct')}%  "
      f"held-out {meta.get('held_out_pct')}%")
print(f"  after reload from disk: taught {100.0*t_ok/t_n:.1f}%  "
      f"held-out {100.0*h_ok/h_n:.1f}%")

print("\n  spot checks:")
for q in ["What is the capital of France?", "What is the capital of Japan?",
          "What is the capital of Brazil?", "What is the capital of Kenya?",
          "hello", "What is the capital of Spain?"]:
    print(f"    U: {q}\n    A: {ask(q)[:60]!r}")

verdict = "PASS" if t_ok / t_n >= 0.95 else "FAIL"
print(f"\n  verdict: {verdict} - the saved checkpoint answers the supplied facts")