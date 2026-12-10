"""Why does the taught model not stop after its answer?

The sentence form is now right ("The capital of France is Paris.") but generation
continues past it with junk ('Paris.o.o.o.o.o'). <eos> is appended to every taught
answer by OnlineLearner._batch, so either the model puts no mass on that id, or the id
is not what generation is watching.

Prints the top tokens AND the probability of <eos> at the position right after a
complete answer, which is the position that decides whether generation halts.
"""
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(errors="replace")

import torch

from neuralforge.core import NeuralForge
from neuralforge.chat import CHAT_PROMPT_TMPL

CK = "checkpoints/medium186_capitals.pt"
ck = torch.load(CK, map_location="cpu", weights_only=False)
cfg = ck["config"]
cfg.device = "cuda"
tok = ck["tokenizer_obj"]
m = NeuralForge(cfg)
m.load_state_dict(ck["model_state_dict"])
m.to("cuda", dtype=torch.float16).eval()

eos = getattr(tok, "eos_id", None)
print(f"eos_id = {eos}")
print(f"special tokens: {getattr(tok, 'special_tokens', None)}")
print(f"decode([eos]) = {tok.decode([eos])!r}")
print(f"encode('<eos>') = {tok.encode('<eos>', add_special_tokens=False)}")
print(f"encode of full answer: "
      f"{tok.encode(' The capital of France is Paris.', add_special_tokens=False)}")

full = CHAT_PROMPT_TMPL.format(prompt="What is the capital of France?")
full += " The capital of France is Paris."
ids = tok.encode(full, add_special_tokens=False)
x = torch.tensor([ids], dtype=torch.long, device="cuda")
with torch.no_grad():
    logits, _, _ = m.forward(x)
probs = torch.softmax(logits[0, -1].float(), -1)
top = torch.topk(probs, 8)
print("\nposition: right after '...Paris.'")
print("  top-8 next tokens:")
for p, t in zip(top.values, top.indices):
    print(f"    {tok.decode([int(t)])!r:<14} {float(p):.4f}")
print(f"\n  P(<eos>) at that position = {float(probs[eos]):.6f}")
print(f"  rank of <eos>            = "
      f"{int((probs > probs[eos]).sum()) + 1} of {probs.numel()}")

# Does it stop if we generate long enough to hit a newline turn marker?
print("\nlonger generation (60 tokens, no repetition penalty):")
ids2 = tok.encode(CHAT_PROMPT_TMPL.format(prompt="What is the capital of Japan?"),
                  add_special_tokens=False)
y = torch.tensor([ids2], dtype=torch.long, device="cuda")
with torch.no_grad():
    out = m.generate(y, max_new_tokens=60, temperature=0.0, top_k=None,
                     top_p=None, repetition_penalty=1.0, eos_id=eos)
gen = out[0].tolist()[len(ids2):]
print(f"  generated {len(gen)} tokens; eos in output: {eos in gen}")
print(f"  {tok.decode(gen)!r}")