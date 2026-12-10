"""Measure the capabilities the project actually cares about, in one command.

    python scripts/eval_model.py --checkpoint checkpoints/medium186_v1.pt

WHY THIS EXISTS

Held-out perplexity is not a sufficient health check, and it is not the metric that
predicts whether the model is useful. Measured on the 186M checkpoints:

  * perplexity 2.17 on held-out data, and yet every factual chat question wrong
  * LoRA teaching drove the taught answers to probability 1.0000 while held-out
    facts stayed at 0/6 and returned a *confidently wrong taught answer*
    ("What is the capital of Spain?" -> "The capital of Spain is Athens.")

Both failure modes had a good perplexity number. This measures what breaks instead,
in five groups:

  1. in-context learning - the root capability. A model that cannot copy a pattern
     from demonstrations in its own context cannot learn by gradient descent either,
     because that is the same operation. Nothing else here matters if this is zero.
  2. chat behaviour - does it answer, stop, and stay on one turn
  3. factual recall - cloze-style, teacher-forced, so it measures knowledge rather
     than the luck of a sampled continuation
  4. raw continuation - fluency and degeneration, independent of chat formatting
  5. tokenizer health - whether newlines survive a round-trip at all

Exit code is 0 even when scores are poor. These are measurements of a model, not a
test suite with a passing threshold; read the numbers and compare them across runs.
Only a load or shape failure exits non-zero.
"""
from __future__ import annotations

import argparse
import gc
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(errors="replace")

import torch

from neuralforge.core import NeuralForge
from neuralforge.chat import CHAT_PROMPT_TMPL, decode_reply, uses_legacy_tokenizer


# --- 1. in-context learning -------------------------------------------------
# Few-shot QA where the answer is never shown for the final question. Any model that
# can do this has learned "copy the pattern from the examples".
ICL_SHOTS = (
    "Q: What color is the sky on a clear day?\nA: Blue.\n\n"
    "Q: How many days are in a week?\nA: Seven.\n\n"
    "Q: What is the capital of Japan?\nA: Tokyo.\n\n"
    "Q: Who wrote Romeo and Juliet?\nA: William Shakespeare.\n\n"
    "Q: What is the capital of France?\nA:"
)
ICL_ANSWER = "Paris"

# --- 3. factual recall, teacher-forced --------------------------------------
# The corpus writes "The capital of France is Paris ." with a space before the
# period, so the prompt must end at "is" and the answer is scored over the token
# sequence that follows. Teacher-forced, so it does not depend on sampling luck.
CLOZE = [
    ("The capital city of France is Paris . The capital city of Germany is", "Berlin"),
    ("The capital city of Italy is Rome . The capital city of Spain is", "Madrid"),
    ("The largest planet in the solar system is Jupiter . The smallest planet is", "Mercury"),
    ("Romeo and Juliet is a play written by William Shakespeare . Hamlet is a play written by", "Shakespeare"),
    ("Water freezes at zero degrees Celsius . Water boils at", "one hundred"),
    ("The chemical symbol for gold is Au . The chemical symbol for silver is", "Ag"),
]

# --- 2. chat probes ---------------------------------------------------------
CHAT_PROBES = [
    "hello",
    "What is the capital of France?",
    "Who wrote Hamlet?",
    "What is 2 + 2?",
    "How do I make pasta?",
]

# --- 4. raw continuation ----------------------------------------------------
PROSE = [
    "The old man sat by the",
    "In the beginning, God",
    "It was a bright cold day in April",
]


def load(path, device, dtype=torch.float16):
    ck = torch.load(path, map_location="cpu", weights_only=False)
    cfg = ck["config"]
    cfg.device = str(device)
    tok = ck.get("tokenizer_obj")
    model = NeuralForge(cfg)
    model.load_state_dict(ck["model_state_dict"])
    model.to(device=device, dtype=dtype).eval()
    meta = ck.get("meta") or {}
    del ck
    gc.collect()
    return model, tok, cfg, meta


def generate(model, tok, device, prompt, max_tokens=60, temp=0.0):
    ids = tok.encode(prompt, add_special_tokens=False)
    x = torch.tensor([ids], dtype=torch.long, device=device)
    with torch.no_grad():
        out = model.generate(x, max_new_tokens=max_tokens, temperature=temp,
                             top_k=None if temp == 0 else 40,
                             top_p=None if temp == 0 else 0.9,
                             repetition_penalty=1.05,
                             eos_id=getattr(tok, "eos_id", None))
    return tok.decode(out[0].tolist()[len(ids):])


def chat(model, tok, device, q, max_tokens=60):
    ids = tok.encode(CHAT_PROMPT_TMPL.format(prompt=q), add_special_tokens=False)
    x = torch.tensor([ids], dtype=torch.long, device=device)
    with torch.no_grad():
        out = model.generate(x, max_new_tokens=max_tokens, temperature=0.0,
                             top_k=None, top_p=None, repetition_penalty=1.05,
                             eos_id=getattr(tok, "eos_id", None))
    return decode_reply(tok, ids, out[0].tolist())


def answer_logprob(model, tok, device, prompt, answer):
    """Mean log-probability of `answer` continuing `prompt`, teacher-forced."""
    ids = tok.encode(prompt, add_special_tokens=False)
    ans = tok.encode(answer, add_special_tokens=False)
    if not ans:
        return None
    x = torch.tensor([ids + ans], dtype=torch.long, device=device)
    with torch.no_grad():
        logits, _, _ = model.forward(x)
    lp = torch.log_softmax(logits[0].float(), -1)
    return float(sum(lp[len(ids) - 1 + i, t].item()
                     for i, t in enumerate(ans)) / len(ans))


def degeneration(text):
    w = text.split()
    if not w:
        return {}
    uniq = len(set(w)) / len(w)
    run = best = 1
    for a, b in zip(w, w[1:]):
        run = run + 1 if a == b else 1
        best = max(best, run)
    return {"words": len(w), "unique_ratio": round(uniq, 3), "max_repeat_run": best}


def main():
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--max-tokens", type=int, default=60)
    ap.add_argument("--json", action="store_true",
                    help="print machine-readable results only")
    a = ap.parse_args()

    if not torch.cuda.is_available():
        print("ERROR: CUDA required", file=sys.stderr)
        return 1
    if not os.path.isfile(a.checkpoint):
        print(f"ERROR: no such checkpoint: {a.checkpoint}", file=sys.stderr)
        return 1

    device = torch.device("cuda")
    model, tok, cfg, meta = load(a.checkpoint, device)

    results = {"checkpoint": a.checkpoint,
               "params": model.count_parameters(),
               "meta": {k: v for k, v in meta.items() if isinstance(v, (int, float, str))}}

    if not a.json:
        print("=" * 72)
        print(f"  {a.checkpoint}")
        print("=" * 72)
        print(f"  params        : {results['params']:,}")
        print(f"  tokenizer     : {type(tok).__name__} "
              f"version={getattr(tok, 'version', 1)} "
              f"legacy={uses_legacy_tokenizer(tok)}")
        if meta:
            print(f"  meta          : {results['meta']}")

    # --- 5. tokenizer health ------------------------------------------------
    probe = "User: hi\nAssistant: hello there\nUser: bye"
    rt = tok.decode(tok.encode(probe, add_special_tokens=False))
    nl_ok = "\n" in rt
    results["tokenizer"] = {"version": getattr(tok, "version", 1),
                            "legacy": uses_legacy_tokenizer(tok),
                            "newline_preserved": nl_ok}
    if not a.json:
        print("\n5. TOKENIZER HEALTH")
        print(f"   newline preserved : {nl_ok}")
        print(f"   round-trip        : {rt!r}")
        if not nl_ok:
            print("   ^ a version-1 tokenizer cannot represent a chat turn boundary.")
            print("     Retrain the tokenizer; no amount of fine-tuning fixes this.")

    # --- 1. in-context learning --------------------------------------------
    icl = generate(model, tok, device, ICL_SHOTS, max_tokens=12, temp=0.0)
    icl = icl.split("\n")[0].strip()
    icl_ok = ICL_ANSWER.lower() in icl.lower()
    results["in_context_learning"] = {"hit": icl_ok, "reply": icl,
                                      "expected": ICL_ANSWER}
    if not a.json:
        print("\n1. IN-CONTEXT LEARNING  (the root capability)")
        print(f"   prompt: 4 QA demos, then an unseen 5th")
        print(f"   reply : {icl[:70]!r}")
        print(f"   score : {'PASS' if icl_ok else 'FAIL - cannot copy a pattern from context'}")
        if not icl_ok:
            print("   ^ this gates everything else. Gradient teaching is the same")
            print("     operation, so LoRA teaching cannot work either.")

    # --- 3. factual recall --------------------------------------------------
    hits, rows = 0, []
    for prompt, want in CLOZE:
        lp = answer_logprob(model, tok, device, prompt, " " + want)
        ok = lp is not None and lp > -3.0     # p >~ 0.05 per token
        hits += ok
        rows.append({"prompt_tail": prompt[-40:], "expected": want,
                     "logprob": None if lp is None else round(lp, 3), "hit": ok})
    results["factual_recall"] = {"hits": hits, "total": len(CLOZE), "detail": rows}
    if not a.json:
        print("\n3. FACTUAL RECALL  (teacher-forced)")
        for r in rows:
            mark = "HIT " if r["hit"] else "miss"
            lp = "n/a" if r["logprob"] is None else f"{r['logprob']:.2f}"
            print(f"   [{mark}] logp {lp:>6}  want {r['expected']:<12} "
                  f"...{r['prompt_tail'][-28:]!r}")
        print(f"   score : {hits}/{len(CLOZE)}")

    # --- 2. chat behaviour --------------------------------------------------
    rows = []
    for q in CHAT_PROBES:
        r = chat(model, tok, device, q, a.max_tokens)
        rows.append({"q": q, "reply": r, **degeneration(r)})
    results["chat"] = rows
    if not a.json:
        print("\n2. CHAT BEHAVIOUR  (greedy)")
        for r in rows:
            print(f"   U: {r['q']}")
            print(f"   A: {r['reply'][:88]!r}")
            if "words" in r:
                print(f"      ({r['words']} words, unique {r['unique_ratio']}, "
                      f"max repeat run {r['max_repeat_run']})")

    # --- 4. raw continuation ------------------------------------------------
    rows = []
    for p in PROSE:
        t = generate(model, tok, device, p, a.max_tokens, temp=0.0)
        rows.append({"prompt": p, "text": t, **degeneration(t)})
    results["prose"] = rows
    if not a.json:
        print("\n4. RAW CONTINUATION  (greedy)")
        for r in rows:
            print(f"   {r['prompt']!r}")
            print(f"     -> {r['text'][:88]!r}")
            if "words" in r:
                print(f"        ({r['words']} words, unique {r['unique_ratio']}, "
                      f"max repeat run {r['max_repeat_run']})")

    if not a.json:
        print("\n" + "=" * 72)
        v = results["tokenizer"]["version"]
        print(f"  tokenizer v{v} | in-context learning "
              f"{'PASS' if icl_ok else 'FAIL'} | facts {hits}/{len(CLOZE)}")
        if v < 2:
            print("  Next step: retrain the tokenizer (v2), then retrain the base model.")
        elif not icl_ok:
            print("  Next step: the tokenizer is fine; the model needs more training")
            print("              tokens or a deduplicated corpus.")
        print("=" * 72)
    else:
        print(json.dumps(results, indent=2, default=str))

    del model
    gc.collect()
    torch.cuda.empty_cache()
    return 0


if __name__ == "__main__":
    sys.exit(main())