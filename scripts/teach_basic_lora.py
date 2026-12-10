#!/usr/bin/env python3
"""
Teach a broad set of BASIC questions to a NeuralForge model with LoRA, and
measure honestly.

    python scripts/teach_basic_lora.py --checkpoint checkpoints/medium186_v2b.pt

Data: data/skills/basic_qa.json (139 pairs: greetings, capitals, science,
animals, literature, everyday how-to, shapes/colours, arithmetic).

WHY THIS IS NOT JUST teach_skill_lora.py WITH A BIGGER JSON

teach_skill_lora.py teaches one narrow skill (country -> capital). Facts inside
one narrow skill share a surface form, so "held-out accuracy" there is close to
meaningless - you either memorised the table or you did not. This teaches a
MIX, which makes the held-out split informative in three ways the narrow one
cannot:

  1. STRATIFIED. The split is drawn per category, so held-out is not accidentally
     all capitals or all arithmetic.

  2. ARITHMETIC IS THE REAL GENERALIZATION TEST. "What is 8 + 5?" is held out
     while "What is 4 + 4?" is taught. The answer is computable, it is in the
     same format, and nobody told it. Facts cannot generalize; arithmetic can.
     If anything transfers, it shows up here and nowhere else.

  3. MATCHING IS ORDER-INDEPENDENT. Scoring by answer recall rather than exact
     substring means "Paris is the capital of France" counts as correct for the
     answer "The capital of France is Paris", and "A spider has eight legs"
     counts for a differently-worded reply.

Reports: taught / held-out / held-out-arithmetic / held-out-format / chat drift.
Nothing is written unless --save is given.
"""

import argparse
import json
import os
import random
import re
import sys
import time

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(errors="replace")

from neuralforge.core import NeuralForge
from neuralforge.chat import CHAT_PROMPT_TMPL, decode_reply
from neuralforge.learning import OnlineLearner
from neuralforge.training.data import read_text_input

CONTROL = ["hello", "how are you?", "good morning", "thank you"]

STOP = set("the a an is are was were of in on at to it its and or "
           "you i we they he she this that my your his her our for with "
           "can do does".split())


def category(q):
    ql = q.lower()
    if "+" in q or " - " in q:
        return "arithmetic"
    if "capital of" in ql:
        return "capital"
    if any(w in ql for w in ("who wrote", "who painted", "author of")):
        return "literature"
    if "baby " in ql or "largest animal" in ql or "octopus" in ql or "owl" in ql:
        return "animal"
    if any(w in ql for w in ("triangle", "square", "pentagon", "sides",
                             "name a color")):
        return "shape_color"
    if ql in ("hello", "hi") or any(w in ql for w in ("thank", "goodbye", "morning",
                                                      "evening", "how are you", "your name",
                                                      "made you", "human")):
        return "greeting"
    if "how do i" in ql or ql.startswith("what do you"):
        return "howto"
    return "science"


def content_tokens(text):
    return [t for t in re.findall(r"[a-z]+", text.lower()) if t not in STOP]


def recall(reply, answer):
    """Fraction of the answer's content words that appear in the reply.

    Order- and phrasing-independent, so paraphrases count. A reply that says
    something else entirely scores near 0.
    """
    want = content_tokens(answer)
    if not want:
        return 0.0
    have = set(content_tokens(reply))
    return sum(w in have for w in want) / len(want)


def load_skill(path, limit=None):
    with open(path, encoding="utf-8") as f:
        raw = json.load(f)
    pairs = [(d["q"], d["a"]) for d in raw if d.get("q") and d.get("a")]
    if limit:
        pairs = pairs[:limit]
    return pairs


def load_model(ckpt, device):
    c = torch.load(ckpt, map_location=device, weights_only=False)
    cfg = c["config"]
    cfg.device = device
    tok = c["tokenizer_obj"]
    m = NeuralForge(cfg)
    m.load_state_dict(c["model_state_dict"])
    m.to(device).eval()
    return m, tok, cfg


def ask(model, tok, question, device, n=28):
    p = CHAT_PROMPT_TMPL.format(prompt=question)
    ids = tok.encode(p, add_special_tokens=False)
    x = torch.tensor([ids], dtype=torch.long, device=device)
    out = model.generate(x, max_new_tokens=n, temperature=0.0,
                         eos_id=getattr(tok, "eos_id", None))
    return decode_reply(tok, ids, out[0].tolist())


def score(model, tok, pairs, device, label, show=0, thresh=0.7):
    """Returns (accuracy, mean_recall, rows)."""
    hits, rec_sum, rows = 0, 0.0, []
    for q, a in pairs:
        reply = ask(model, tok, q, device)
        r = recall(reply, a)
        ok = r >= thresh
        hits += ok
        rec_sum += r
        rows.append((q, a, reply, r, ok))
    if show:
        print(f"\n  {label} samples:")
        for q, a, reply, r, ok in rows[:show]:
            print(f"    [{'OK ' if ok else '   '}] {q}")
            print(f"           want {a!r}")
            print(f"           got  {reply.strip()[:74]!r}  (recall {r:.2f})")
    n = max(1, len(pairs))
    return hits / n, rec_sum / n, rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", default="checkpoints/medium186_v2b.pt")
    ap.add_argument("--skill", default="data/skills/basic_qa.json")
    ap.add_argument("--replay-data", default="data/combined_conv.txt",
                    help="Replay the distribution you want to KEEP (chat), not prose")
    ap.add_argument("--held-out-frac", type=float, default=0.3)
    ap.add_argument("--epochs", type=int, default=25)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--rank", type=int, default=16)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--replay-weight", type=float, default=4.0)
    ap.add_argument("--replay-batch", type=int, default=4)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--no-lora", action="store_true")
    ap.add_argument("--save", default=None)
    ap.add_argument("--tmp", default=".")
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    random.seed(args.seed)
    torch.manual_seed(args.seed)

    pairs = load_skill(args.skill)

    # Stratified split: shuffle within each category, then take the held-out
    # fraction from each, so held-out mirrors the taught mix.
    by_cat = {}
    for q, a in pairs:
        by_cat.setdefault(category(q), []).append((q, a))
    taught, held = [], []
    for cat, items in sorted(by_cat.items()):
        items = list(items)
        random.shuffle(items)
        k = max(1, round(len(items) * args.held_out_frac))
        held.extend(items[:k])
        taught.extend(items[k:])
    random.shuffle(taught)
    random.shuffle(held)

    cats = ", ".join(f"{c}={len(v)}" for c, v in sorted(by_cat.items()))
    print("=" * 78)
    print(f"  BASIC QA SKILL  ({len(pairs)} pairs from {args.skill})")
    print(f"  mix      : {cats}")
    print(f"  taught   {len(taught)}  |  held out {len(held)}")
    print(f"  model    : {args.checkpoint}")
    print(f"  mode     : {'full fine-tune' if args.no_lora else f'LoRA rank {args.rank}'}"
          f"  |  replay {args.replay_data}")
    print("=" * 78)

    model, tok, cfg = load_model(args.checkpoint, device)

    held_arith = [p for p in held if category(p[0]) == "arithmetic"]

    print("\n--- BEFORE ---")
    t_acc0, t_rec0, _ = score(model, tok, taught, device, "taught", show=3)
    h_acc0, h_rec0, _ = score(model, tok, held, device, "held-out", show=4)
    a_acc0, _, _ = score(model, tok, held_arith, device, "held-out arithmetic",
                         show=3)

    replay_text = read_text_input(args.replay_data)[:2_000_000]
    learner = OnlineLearner(
        model, tok, cfg, lr=args.lr, device=device,
        feedback_path=os.path.join(args.tmp, "basic_qa_feedback.jsonl"),
        replay_text=replay_text, replay_batch=args.replay_batch,
        replay_weight=args.replay_weight, teach_with_dropout=False,
        lora_rank=None if args.no_lora else args.rank,
    )
    learner.watch_control_prompts(CONTROL)

    lessons = [(CHAT_PROMPT_TMPL.format(prompt=q), a) for q, a in taught]
    print(f"\n--- TEACHING {len(lessons)} lessons, {args.epochs} epochs ---")
    t0 = time.time()
    res = learner.teach_many(lessons, epochs=args.epochs, batch_size=args.batch_size,
                             progress_prefix="  teach")
    dt = time.time() - t0
    print(f"  {res['steps']} steps in {dt:.0f}s ({dt/60:.1f} min)  "
          f"loss {res['loss_before']:.3f} -> {res['loss_after']:.3f}")

    print("\n--- AFTER ---")
    t_acc, t_rec, _ = score(model, tok, taught, device, "taught", show=3)
    h_acc, h_rec, _ = score(model, tok, held, device, "held-out", show=4)
    a_acc, a_rec, _ = score(model, tok, held_arith, device, "held-out arithmetic",
                            show=3)

    rep = learner.check_regression()
    print("\n  control prompts (untaught):")
    for row in rep["rows"]:
        print(f"    {row['prompt']:<14} {row['current_reply'].strip()[:58]}")

    print("\n" + "=" * 78)
    print(f"  {'':<24}{'before':>10}{'after':>10}{'delta':>10}")
    print("-" * 78)
    print(f"  {'taught acc':<24}{t_acc0:>9.1%}{t_acc:>10.1%}{t_acc-t_acc0:>+10.1%}")
    print(f"  {'held-out acc':<24}{h_acc0:>9.1%}{h_acc:>10.1%}{h_acc-h_acc0:>+10.1%}")
    print(f"  {'held-out ARITHMETIC acc':<24}{a_acc0:>9.1%}{a_acc:>10.1%}{a_acc-a_acc0:>+10.1%}")
    print(f"  {'held-out mean recall':<24}{h_rec0:>9.1%}{h_rec:>10.1%}{h_rec-h_rec0:>+10.1%}")
    print(f"  {'chat drift (NLL)':<24}{'':>10}{rep['mean_nll_delta']:>+10.2f}")
    print("=" * 78)
    print("  taught acc           = installed; guaranteed to rise, proves little")
    print("  held-out acc         = questions it never saw; the honest number")
    print("  held-out arithmetic  = computable + same format + never taught.")
    print("                         The only row that can show real transfer.")
    print("  chat drift           = NLL rise on its own former replies")

    if args.save:
        print(f"\n  saved -> {learner.save(args.save)}")


if __name__ == "__main__":
    main()