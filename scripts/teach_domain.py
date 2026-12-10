"""Teach one narrow skill with LoRA, and measure held-out accuracy properly.

    python scripts/teach_domain.py --skill data/skills/country_capital.json
    python scripts/teach_domain.py --skill <file> --ask "What is the capital of Peru?"

WHY THIS SHAPE

`teach_eval.py` proved that LoRA memorizes and does not generalize on this base
model: 6/6 taught, 0/6 held-out, with a wrong TAUGHT answer returned confidently.
In-context learning is 0, which is the same limitation showing up in two places.

So this does not try to make the model knowledgeable. It makes it reliable over a
domain you control, where generalization is not required - you are supplying the
facts, not asking it to infer them.

The measurement that matters is held-out accuracy: facts deliberately withheld from
teaching. A tool that only reports what it taught is reporting nothing. Split is by
deterministic hash so it is stable across runs.

GUARDS
  - joint teaching (all lessons in every step), never sequential
  - LoRA only, so the base weights are never touched and a bad run is discardable
  - replay buffer over the real chat corpus, since replaying prose while prompting
    with chat is close to a no-op (measured: +0.65 chat drift vs +0.04)
  - dropout off during teaching, so the reported loss delta is honest
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import os
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(errors="replace")

import torch

from neuralforge.core import NeuralForge
from neuralforge.chat import CHAT_PROMPT_TMPL, decode_reply
from neuralforge.learning import OnlineLearner
from neuralforge.learning.lora import merge_lora

DEFAULT_SKILL = "data/skills/country_capital.json"


def load_skill(path):
    """Return list of (question, answer) from a few JSON shapes."""
    with open(path, encoding="utf-8") as f:
        raw = json.load(f)
    if isinstance(raw, dict):
        raw = raw.get("items") or raw.get("data") or list(raw.values())
    pairs = []
    for row in raw:
        if isinstance(row, dict):
            q = a = None
            for qk in ("question", "q", "prompt", "user"):
                if qk in row:
                    q = row[qk]
                    break
            for ak in ("answer", "a", "response", "assistant", "value"):
                if ak in row:
                    a = row[ak]
                    break
            if q is None and "country" in row and "city" in row:
                q, a = f"What is the capital of {row['country']}?", row["city"]
            if q and a:
                pairs.append((str(q), str(a)))
        elif isinstance(row, (list, tuple)) and len(row) == 2:
            pairs.append((str(row[0]), str(row[1])))
    return pairs


def terminate(answer, suffix):
    """Append the corpus's real turn separator to a taught answer.

    Why not <eos>: this tokenizer has no <eos> in its vocabulary. encode('<eos>')
    returns four ordinary character tokens ([64, 105, 553, 66]) while the special id
    is 2, and decode([2]) is the empty string. So OnlineLearner._batch appends an id
    the model can never learn to emit - measured on the previous checkpoint,
    P(<eos>) directly after a complete answer was 0.000125, and generation ran on for
    60 tokens looping on 'o'.

    "\\n\\n" is the actual turn boundary in combined_conv.txt and IS representable by a
    v2 tokenizer, so teaching it and cutting there uses vocabulary the model has.
    """
    return answer + suffix


def sentence_answer(question, answer, template):
    """Wrap a bare answer in a sentence, for use as --answer-template.

    Measured reason this matters: teaching bare answers ("Kabul") against a
    sentence-form chat corpus produced correct answers followed by junk -
    ' Pariso-Ville', ' Nairobic Vaduz' - because the model learned "emit the fact
    immediately" with no learned shape for where to stop. <eos> is already appended
    to every taught answer by OnlineLearner._batch, so the missing piece is the
    sentence the model is expected to be inside when it stops.

    {a} expands to the answer. When the question matches "What is the <attr> of
    <subject>?" the subject is also available as {subject}, which is what makes a
    declarative sentence possible instead of just prefixing "Answer: ".
    """
    if not template:
        return answer
    subject = ""
    words = question.strip().rstrip("?").split()
    low = [w.lower() for w in words]
    if "of" in low and low.index("of") >= 3:
        subject = " ".join(words[low.index("of") + 1:])
    # The template supplies its own punctuation, so an answer that already ends in a
    # period would produce "Washington, D.C.." - visibly wrong text being taught.
    bare = answer.rstrip()
    if bare.endswith("."):
        bare = bare[:-1]
    try:
        return template.format(a=bare, subject=subject or question.strip(),
                               q=question)
    except (KeyError, IndexError):
        return answer


def bucket(key, held_out_frac=0.25):
    """Deterministic split by hash so the same items stay held out across runs."""
    h = int(hashlib.md5(key.encode()).hexdigest()[:8], 16) % 1000
    return (h / 1000.0) < held_out_frac


def split_pairs(pairs, held_out_frac):
    taught = [p for p in pairs if not bucket(p[0], held_out_frac)]
    held = [p for p in pairs if bucket(p[0], held_out_frac)]
    return taught, held


def build(ckpt, device, rank, lr, replay=None, replay_weight=1.0):
    ck = torch.load(ckpt, map_location="cpu", weights_only=False)
    cfg = ck["config"]
    cfg.device = str(device)
    tok = ck["tokenizer_obj"]
    m = NeuralForge(cfg)
    m.load_state_dict(ck["model_state_dict"])
    m.to(device).eval()
    lrn = OnlineLearner(m, tok, cfg, lr=lr, device=str(device), steps=6,
                        eos_id=getattr(tok, "eos_id", 2), lora_rank=rank,
                        replay_text=replay, replay_weight=replay_weight)
    return m, tok, cfg, lrn


def ask(m, tok, device, q, mt=32, temp=0.0, cut=True):
    ids = tok.encode(CHAT_PROMPT_TMPL.format(prompt=q), add_special_tokens=False)
    x = torch.tensor([ids], dtype=torch.long, device=device)
    with torch.no_grad():
        out = m.generate(x, max_new_tokens=mt, temperature=temp,
                         top_k=None if temp == 0 else 40,
                         top_p=None if temp == 0 else 0.9,
                         repetition_penalty=1.05,
                         eos_id=getattr(tok, "eos_id", None))
    return decode_reply(tok, ids, out[0].tolist(), stop_at_blank_line=cut)


def write_progress(path, **kw):
    """Publish live progress for scripts/monitor_server.py to render.

    Written atomically (temp + rename) because the dashboard polls every few
    seconds and a partially-written JSON file would make it show an error state
    during a run that is in fact fine.
    """
    if not path:
        return
    try:
        kw["updated"] = time.time()
        tmp = path + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(kw, f, indent=2, default=str)
        os.replace(tmp, path)
    except Exception:
        pass


def hits(m, tok, device, pairs, needle_of, label, show=0, cut=True):
    n = ok_n = 0
    shown = 0
    print(f"\n  {label}  ({len(pairs)} items)")
    for q, a in pairs:
        r = ask(m, tok, device, q, cut=cut)
        # The taught answer now carries a "\n\n" terminator, so the needle has to be
        # compared against the answer with whitespace and trailing punctuation removed.
        want = needle_of(a).lower()
        ok = want in r.lower()
        n += 1
        ok_n += ok
        if shown < show:
            print(f"    [{'HIT ' if ok else 'miss'}] {q}\n          {r[:60]!r}")
            shown += 1
    print(f"    -> {ok_n}/{n} = {100.0*ok_n/max(1,n):.1f}%")
    return ok_n, n


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--checkpoint", default="checkpoints/medium186_v2b.pt")
    ap.add_argument("--skill", default=DEFAULT_SKILL)
    ap.add_argument("--rank", type=int, default=16)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--epochs", type=int, default=120)
    ap.add_argument("--held-out-frac", type=float, default=0.25)
    ap.add_argument("--replay", default="data/combined_conv.txt")
    ap.add_argument("--replay-weight", type=float, default=1.0)
    ap.add_argument("--needle", default=None,
                    help="substring that counts as correct; default: the answer text")
    ap.add_argument("--ask", nargs="*", default=[],
                    help="after training, ask these and print the replies")
    ap.add_argument("--save", default=None)
    ap.add_argument("--answer-suffix", default="\n\n",
                    help="appended to every taught answer as the turn terminator. The "
                         "default is the corpus's real separator. Do not use <eos>: "
                         "this tokenizer has no such token, so it cannot be emitted.")
    ap.add_argument("--answer-template", default=None,
                    help="wrap each answer in a sentence before teaching, e.g. "
                         "'The capital of {subject} is {a}.'  Bare answers against "
                         "a sentence-form corpus produce correct answers trailed by "
                         "junk (' Pariso-Ville').")
    ap.add_argument("--progress-json", default=None,
                    help="write live progress here for scripts/monitor_server.py")
    ap.add_argument("--held-out-is-meaningful", action="store_true",
                    help="Set when the skill teaches a RULE rather than independent "
                         "facts, so held-out accuracy measures generalization. Leave "
                         "off for lookup skills (country->capital, dictionary "
                         "entries), where each item stands alone and nothing can be "
                         "inferred from the others.")
    a = ap.parse_args()
    device = torch.device("cuda")

    pairs = load_skill(a.skill)
    if pairs:
        before = pairs[0][1]
        if a.answer_template:
            pairs = [(q, sentence_answer(q, ans, a.answer_template))
                     for q, ans in pairs]
        if a.answer_suffix:
            pairs = [(q, terminate(ans, a.answer_suffix)) for q, ans in pairs]
        if pairs:
            print(f"  answer form: {before!r} -> {pairs[0][1]!r}")
    if not pairs:
        print(f"no (question, answer) pairs parsed from {a.skill}")
        return 1
    taught, held = split_pairs(pairs, a.held_out_frac)
    if not held:
        print("held-out split empty; lower --held-out-frac")
        return 1

    def needle(ans):
        if a.needle:
            return a.needle
        # Strip the terminator and any trailing punctuation: the taught answer is now
        # "The capital of France is Paris.\n\n" and the reply is the same text without
        # the suffix. Comparing raw strings would never match.
        return ans.strip().rstrip(".")

    print("=" * 74)
    print(f"SKILL: {a.skill}")
    print(f"  {len(pairs)} facts -> {len(taught)} taught, {len(held)} HELD OUT "
          f"({a.held_out_frac:.0%})")
    print(f"base: {os.path.basename(a.checkpoint)}   "
          f"lora r={a.rank} lr={a.lr} epochs={a.epochs}")
    print(f"replay: {a.replay or 'off'} (weight {a.replay_weight})")
    print("=" * 74)

    m, tok, cfg, lrn = build(a.checkpoint, device, a.rank, a.lr,
                             a.replay, a.replay_weight)

    write_progress(a.progress_json, phase="baseline", skill=a.skill,
                   pct=0.0, total_items=len(pairs), taught=len(taught),
                   held=len(held), detail="scoring the untrained model")
    b_t, nt = hits(m, tok, device, taught, needle, "BEFORE  taught set", show=3)
    b_h, nh = hits(m, tok, device, held, needle, "BEFORE  held-out set", show=3)

    # Report progress out of band. teach_many prints to stdout, which is fine in a
    # terminal but invisible to the dashboard, and the teaching phase is most of the
    # wall clock - so the UI would sit on "baseline" for minutes.
    def _on_epoch(ep, epochs_total, loss, steps, elapsed):
        write_progress(a.progress_json, phase="teaching", skill=a.skill,
                       epoch=ep, epochs=epochs_total,
                       pct=round(100.0 * ep / max(1, epochs_total), 1),
                       loss=round(loss, 4), steps=steps,
                       elapsed_s=round(elapsed, 1), total_items=len(pairs),
                       taught=len(taught), held=len(held),
                       detail=f"epoch {ep}/{epochs_total}")

    res = lrn.teach_many(
        [(CHAT_PROMPT_TMPL.format(prompt=q), " " + ans) for q, ans in taught],
        epochs=a.epochs, batch_size=8, shuffle=True,
        progress_prefix="  teaching",
        progress_callback=_on_epoch)

    # Only re-score taught items occasionally: each score is ~190 greedy generations,
    # which at ~0.3 s each is over a minute of GPU time that is otherwise spent
    # teaching. Held-out is small and always scored at the end.
    print(f"\n  taught jointly: {res['steps']} steps, "
          f"loss {res['loss_before']:.3f} -> {res['loss_after']:.3f}")

    a_t, _ = hits(m, tok, device, taught, needle, "AFTER   taught set", show=3)
    write_progress(a.progress_json, phase="scoring", skill=a.skill, pct=92.0,
                   total_items=len(pairs), taught=len(taught), held=len(held),
                   detail="scoring taught set")
    a_h, _ = hits(m, tok, device, held, needle, "AFTER   held-out set (the real number)",
                  show=5)

    if a.ask:
        print("\n  ad-hoc:")
        for q in a.ask:
            print(f"    U: {q}\n    A: {ask(m, tok, device, q)[:100]!r}")

    print("\n" + "=" * 74)
    taught_pct = 100.0 * a_t / max(1, nt)
    held_pct = 100.0 * a_h / max(1, nh)
    print(f"  taught   {b_t}/{nt} -> {a_t}/{nt}  ({taught_pct:.1f}%)")
    print(f"  HELD OUT {b_h}/{nh} -> {a_h}/{nh}  ({held_pct:.1f}%)")

    # Which metric matters depends on the KIND of skill, and conflating them produces
    # a wrong verdict.
    #
    # A LOOKUP skill ("what is the capital of Peru?") stores one independent fact per
    # item. Nothing in "What is the capital of Spain?" implies Madrid, so held-out
    # accuracy is not a measure of generalization here - it is a measure of facts the
    # model was never given. Scoring it that way makes a perfectly good lookup table
    # look like a total failure: measured, 99.5% taught vs 0% held out on the same
    # run, and the 0% is arithmetic, not a defect.
    #
    # A PATTERN skill teaches a rule ("how do I address an envelope") where held-out
    # accuracy is the real test, and 0% there does mean the model learned nothing but
    # the examples.
    #
    # So: lookup -> the taught set is the deliverable. pattern -> held-out is.
    if a.held_out_is_meaningful:
        if held_pct >= 80:
            print("  verdict  RELIABLE - it generalizes to facts it was never taught.")
        elif held_pct >= 40:
            print(f"  verdict  PARTIAL ({held_pct:.0f}% held out). Usable with caveats.")
        else:
            print(f"  verdict  NOT GENERALIZING ({held_pct:.0f}% held out) - "
                  f"it memorized the examples.")
    else:
        print("  skill type: LOOKUP (each fact is independent, nothing to infer)")
        if taught_pct >= 95:
            print(f"  verdict  USABLE - {taught_pct:.1f}% of the facts you supplied "
                  f"are answered correctly.")
            print("           Held-out 0% is expected here and is not a defect: the")
            print("           withheld facts were never supplied and cannot be inferred.")
            print("           To cover them, add them to the skill file and retrain -")
            print("           that is what a lookup table is for.")
        elif taught_pct >= 80:
            print(f"  verdict  MOSTLY USABLE ({taught_pct:.1f}%). Raise --epochs or")
            print("           --lr to push the last few.")
        else:
            print(f"  verdict  NOT USABLE ({taught_pct:.1f}%). Raise --epochs/--lr.")
        if a_h < b_h:
            print(f"           note: held-out went {b_h} -> {a_h}. Teaching made the")
            print("           withheld facts wrong rather than merely unknown.")
    print("=" * 74)

    if a.save:
        # merge_lora mutates the model IN PLACE and returns the number of layers it
        # folded, not the model. Treating its return value as a module raises
        # "AttributeError: 'int' object has no attribute 'state_dict'".
        n_merged = merge_lora(m) if a.rank else 0
        torch.save({"config": cfg, "tokenizer_obj": tok,
                    "model_state_dict": m.state_dict(),
                    "meta": {"skill": a.skill, "lora_rank": a.rank,
                             "lora_layers_merged": n_merged,
                             "taught": len(taught), "held_out": len(held),
                             "held_out_hits": a_h, "held_out_total": nh,
                             "held_out_pct": round(held_pct, 1),
                             "taught_pct": round(taught_pct, 1)}}, a.save)
        print(f"saved {a.save}  ({n_merged} LoRA layers merged into base weights)")

    write_progress(a.progress_json, phase="done", skill=a.skill, pct=100.0,
                   total_items=len(pairs), taught=len(taught), held=len(held),
                   taught_pct=round(taught_pct, 1),
                   held_out_pct=round(held_pct, 1),
                   saved=a.save, detail="finished")

    del m
    gc.collect()
    torch.cuda.empty_cache()
    return 0


if __name__ == "__main__":
    sys.exit(main())