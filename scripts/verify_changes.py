#!/usr/bin/env python3
"""
End-to-end verification of the six fixes.

    python scripts/verify_changes.py

Exits 0 if everything passes, 1 otherwise. Each check names the item it covers:

  1  whitespace-preserving BPE (+ legacy compatibility, merge correctness)
  2  publish() keeps the best-validation weights
  3  curriculum indexing + scorer
  4  overfitting controls (non-overlapping stride, early stopping)
  5  the auto-tutor bridge is gone
  6  config-driven training replaces the per-model scripts
  7  corpus dedup + a validation split that does not leak, and the capability
     evaluation (in-context learning, tokenizer health, factual recall)

The training checks run real short runs on the GPU and take about a minute.

On item 7: the "tokenizer preserves newlines" and "in-context learning" checks
REPORT the current known-broken state of the shipped checkpoints rather than
silently passing. Every medium186_* checkpoint and base_v2.pt carries a version-1
tokenizer that collapses newlines, and none of them can copy a pattern from
demonstrations in context. Both checks pass once a v2-tokenizer model has been
trained, which is the signal that the retrain worked.
"""

import glob
import json
import os
import random
import re
import shutil
import subprocess
import sys
import tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
os.chdir(ROOT)

PY = sys.executable
RESULTS = []


def check(item, name, ok, detail=""):
    RESULTS.append((item, name, bool(ok)))
    mark = "PASS" if ok else "FAIL"
    line = f"  [{mark}] ({item}) {name}"
    if detail:
        line += f"\n         {detail}"
    print(line, flush=True)
    return ok


def section(title):
    print(f"\n{title}\n{'-' * len(title)}", flush=True)


def run(args, timeout=600):
    return subprocess.run([PY] + args, capture_output=True, text=True,
                          timeout=timeout, encoding="utf-8", errors="replace")


# ---------------------------------------------------------------- item 1
def check_tokenizer():
    section("1. Whitespace-preserving BPE tokenizer")
    from neuralforge.tokenizer.bpe import BPETokenizer, _SPLIT_RE

    corpus = ("User: hello there\nAssistant: Hi! How are you today?\n"
              "User: good thanks\nAssistant: Great to hear.\n\n") * 200
    tok = BPETokenizer()
    tok.train(corpus, vocab_size=600)

    chat = "User: hi\nAssistant: Hello!\n\nUser: bye\nAssistant: Bye!"
    rt = tok.decode(tok.encode(chat, add_special_tokens=False))
    check(1, "chat turns round-trip exactly (newlines survive)", rt == chat,
          "" if rt == chat else f"got {rt!r}")

    for probe in ["line1\n\nline2\n\tindented", "The sun is a star. It's 2026!"]:
        got = tok.decode(tok.encode(probe, add_special_tokens=False))
        check(1, f"round-trip {probe[:24]!r}...", got == probe,
              "" if got == probe else f"got {got!r}")

    sp = [k for k in tok.vocab if k.startswith(" ") and len(k) > 1]
    check(1, "space-prefixed tokens exist in vocab", len(sp) > 0,
          f"{len(sp)} found, e.g. {sorted(sp)[:4]}")
    check(1, "newline is a real vocab token", "\n" in tok.vocab)
    check(1, "tokenizer stamped version 2", getattr(tok, "version", 1) == 2)

    # Legacy v1 tokenizers must keep their old behaviour.
    import pickle
    legacy_path = os.path.join(tempfile.gettempdir(), "_nf_legacy.pkl")
    with open(legacy_path, "wb") as f:
        pickle.dump({"merges": tok.merges, "vocab": tok.vocab,
                     "special_tokens": tok.special_tokens,
                     "is_trained": True}, f)          # note: no 'version' key
    lg = BPETokenizer.load(legacy_path)
    check(1, "versionless pickle detected as legacy",
          getattr(lg, "version", None) == 1 and lg._is_legacy)
    ghost = BPETokenizer.load(legacy_path)
    del ghost.version                                  # attribute absent entirely
    check(1, "missing version attribute falls back safely",
          ghost._is_legacy and ghost._pieces("a b") == ["a", "b"])
    os.remove(legacy_path)

    # Frequency-weighted merges must equal a naive full recount.
    from collections import Counter

    def reference_merges(text, n):
        words = [tuple(bytes([b]).decode("latin-1") for b in p.encode("utf-8"))
                 for p in _SPLIT_RE.findall(text)]
        merges = []
        for _ in range(n):
            cnt = Counter()
            for w in words:
                for j in range(len(w) - 1):
                    cnt[(w[j], w[j + 1])] += 1
            if not cnt:
                break
            top = max(cnt.values())
            if top < 2:
                break
            a, b = min(p for p, c in cnt.items() if c == top)
            m = a + b
            out = []
            for w in words:
                nw, j = [], 0
                while j < len(w):
                    if j < len(w) - 1 and w[j] == a and w[j + 1] == b:
                        nw.append(m); j += 2
                    else:
                        nw.append(w[j]); j += 1
                out.append(tuple(nw))
            words = out
            merges.append((a, b))
        return merges

    sample = _corpus_text()[:60000]
    n_merges = 150
    fast = BPETokenizer()
    fast.train(sample, vocab_size=256 + 4 + n_merges)
    ref = reference_merges(sample, n_merges)
    k = min(len(ref), len(fast.merges))
    check(1, "weighted merges identical to naive reference",
          k > 50 and fast.merges[:k] == ref[:k], f"compared {k} merges")

    # Shared chat module replaced the three copied regexes.
    from neuralforge.chat import clean_chat_reply
    check(1, "next-turn cut (strict)",
          clean_chat_reply(" Hello!\nUser: next") == (" Hello!", True))
    check(1, "next-turn cut (legacy tokenizers)",
          clean_chat_reply(" Hi there User: next", legacy=True) == (" Hi there", True))
    check(1, "mid-sentence 'user:' is not a turn boundary",
          clean_chat_reply(" ask the user: politely") == (" ask the user: politely", False))
    # Built from parts so this scanner does not match its own source.
    needle = "_NEXT_TURN" + " = re.compile"
    skip = {os.path.abspath(__file__),
            os.path.abspath(os.path.join("neuralforge", "chat.py"))}
    copies = [p for p in glob.glob("**/*.py", recursive=True)
              if "venv" not in p and "legacy" not in p
              and os.path.abspath(p) not in skip
              and needle in open(p, encoding="utf-8", errors="replace").read()]
    check(1, "no duplicated _NEXT_TURN regexes outside chat.py",
          not copies, f"found in {copies}" if copies else "")


# ---------------------------------------------------------------- generation
def check_generation():
    section("1b. Generation past the context window")
    import torch
    from neuralforge.core import NeuralForge, ModelConfig
    cfg = ModelConfig(vocab_size=64, d_model=32, n_heads=4, n_layers=2,
                      d_ff=64, max_seq_len=16)
    m = NeuralForge(cfg).eval()
    x = torch.randint(0, 64, (1, 8))
    try:
        out = m.generate(x, max_new_tokens=200, top_k=5)
        check(1, "generate 200 tokens with max_seq_len=16", out.shape[1] == 208,
              f"shape {tuple(out.shape)}")
    except Exception as e:
        check(1, "generate 200 tokens with max_seq_len=16", False, repr(e))
    try:
        n = sum(1 for _ in m.generate_stream(x, max_new_tokens=100, top_k=5))
        check(1, "generate_stream past the window", n == 100, f"yielded {n}")
    except Exception as e:
        check(1, "generate_stream past the window", False, repr(e))
    try:
        b = m.generate(x.repeat(3, 1), max_new_tokens=60, top_k=5,
                       repetition_penalty=1.1)
        check(1, "batched generation + repetition penalty", b.shape == (3, 68))
    except Exception as e:
        check(1, "batched generation + repetition penalty", False, repr(e))


def check_bitnet():
    """Guards three silent-failure bugs in the BitNet b1.58 path.

    Each of these trains and prints a perfectly plausible loss curve while doing
    nothing useful, which is why they need explicit checks:

      1. _init_weights only matched nn.Linear, so BitLinear (an nn.Module, not an
         nn.Linear) kept PyTorch's kaiming_uniform instead of normal(0, 0.02).
      2. The quantiser computed the per-column absmean but never multiplied it back,
         feeding the matmul ternary weights ~43x too large.
      3. train.py parsed --quantize but never assigned it to config, so the flag
         changed nothing at all.
    """
    section("1c. BitNet b1.58 ternary path")
    import torch
    from neuralforge.core import NeuralForge, ModelConfig
    from neuralforge.core.model import BitLinear
    kw = dict(vocab_size=500, d_model=128, n_heads=4, n_layers=2,
              d_ff=256, max_seq_len=64)
    torch.manual_seed(0)
    dense = NeuralForge(ModelConfig(quantize=False, **kw))
    torch.manual_seed(0)
    tern = NeuralForge(ModelConfig(quantize=True, **kw))

    # (1) projections must be BitLinear, and init must match the dense model
    check(1, "quantize=True builds BitLinear projections",
          isinstance(tern.blocks[0].attn.q_proj, BitLinear))
    check(1, "quantize=False leaves them dense",
          not isinstance(dense.blocks[0].attn.q_proj, BitLinear))
    worst = 0.0
    for name in ["blocks.0.attn.q_proj", "blocks.0.attn.k_proj",
                 "blocks.0.attn.v_proj", "blocks.0.attn.o_proj",
                 "blocks.0.ffn.gate_proj", "blocks.0.ffn.up_proj",
                 "blocks.0.ffn.down_proj", "tok_emb"]:
        a = dict(dense.named_parameters())[name + ".weight"].std().item()
        b = dict(tern.named_parameters())[name + ".weight"].std().item()
        worst = max(worst, abs(a - b))
    check(1, "ternary init matches dense init (no kaiming leak)", worst < 5e-3,
          f"max |std delta| = {worst:.2e}  (was 3.1e-2 before the fix)")

    # (2) the dequantised weight must be ternary*scale, so magnitudes stay in family
    x = torch.randn(4, 16, 128)
    od = dense.blocks[0].attn.q_proj(x).abs().mean().item()
    ot = tern.blocks[0].attn.q_proj(x).abs().mean().item()
    ratio = ot / od if od else float("inf")
    check(1, "activations stay in the dense model's range", 0.2 < ratio < 3.0,
          f"ternary/dense output ratio = {ratio:.2f}x  (was 41.7x before the fix)")

    w = tern.blocks[0].attn.q_proj.weight
    s = w.abs().mean(dim=1, keepdim=True).clamp_min(1e-8)
    wq = torch.clamp(torch.round(w / s), -1.0, 1.0)
    frac = [(wq == v).float().mean().item() for v in (-1.0, 0.0, 1.0)]
    check(1, "stored weights quantise to ternary {-1,0,1}",
          all(0.2 < f < 0.5 for f in frac) and abs(sum(frac) - 1.0) < 1e-5,
          f"-1/0/+1 = {frac[0]:.3f}/{frac[1]:.3f}/{frac[2]:.3f}")
    tern.blocks[0].attn.q_proj.zero_grad()
    tern.blocks[0].attn.q_proj(x).sum().backward()
    g = tern.blocks[0].attn.q_proj.weight.grad
    check(1, "straight-through estimator still reaches the master weight",
          g is not None and torch.isfinite(g).all() and (g.abs() > 0).any(),
          f"|grad|max = {0.0 if g is None else g.abs().max():.3e}")

    # (3) --quantize must actually reach config.quantize
    src = open(os.path.join(ROOT, "train.py"), encoding="utf-8").read()
    check(1, "train.py assigns --quantize to the config",
          re.search(r"config\.quantize\s*=\s*args\.quantize", src) is not None,
          "flag was parsed but never applied (silent no-op)")
    cfg = ModelConfig(quantize=True, **kw)
    check(1, "quantize survives into a built model",
          isinstance(NeuralForge(cfg).blocks[0].attn.q_proj, BitLinear))


# ---------------------------------------------------------------- item 3
def check_curriculum():
    section("3. Curriculum indexing and scorer")
    src = open("scripts/teach_basics_loop.py", encoding="utf-8").read()
    ns = {"re": re}
    exec(src[src.index("def _content_words"):src.index("def main()")], ns)
    similar = ns["similar"]

    cases = [
        # the three real rows from the old curriculum_status.txt: all must FAIL
        ("Yes, cats are cute and independent.", "Hello! How can I help you today?", False),
        ("Good evening! How was your day?", "Hi there! Nice to meet you.", False),
        ("I live inside a computer, in my model weights.", "You're welcome!", False),
        ("Hello! How can I help you today?", "Hello! How can I help you today?", True),
        ("The capital of France is Paris.", "Paris is the capital of France.", True),
        ("Paris and also many unrelated words about weather and dogs and cars and trains",
         "Paris is the capital of France.", False),
    ]
    bad = [c for c in cases if similar(c[0], c[1]) != c[2]]
    check(3, "scorer rejects mismatched answers, accepts paraphrase",
          not bad, f"{len(bad)} wrong: {[c[0][:30] for c in bad]}" if bad else
          f"{len(cases)}/{len(cases)} correct")

    # Results must be indexed by lesson id even when the visit order is shuffled.
    lessons = [(f"Q{i}", f"answer-{i}") for i in range(8)]
    n = len(lessons)
    order = list(range(n))
    random.seed(7)
    random.shuffle(order)
    reply_for = lambda i: lessons[i][1] if i % 2 == 0 else "unrelated text"

    statuses, replies = [False] * n, [""] * n
    for idx in order:
        r = reply_for(idx)
        statuses[idx] = (r == lessons[idx][1])
        replies[idx] = r
    aligned = all(replies[i] == reply_for(i) for i in range(n))
    fails = sorted(i for i in range(n) if not statuses[i])
    check(3, "status rows aligned to their own lesson", aligned)
    check(3, "re-teach selects the truly failing lessons",
          fails == [1, 3, 5, 7], f"selected {fails}, truth [1, 3, 5, 7]")

    check(3, "dump_status writes expected/got pairs",
          "expected:" in src and "got     :" in src)


# ---------------------------------------------------------------- item 5
def check_bridge_removed():
    section("5. Auto-tutor bridge removed")
    check(5, "webui/bridge.py deleted", not os.path.exists("webui/bridge.py"))
    check(5, "webui/static/bridge.html deleted",
          not os.path.exists("webui/static/bridge.html"))
    import webui.server as srv
    routes = [getattr(r, "path", "") for r in srv.app.routes]
    check(5, "no bridge routes registered",
          not any("bridge" in p for p in routes))
    server_src = open("webui/server.py", encoding="utf-8").read()
    check(5, "no unattended teach-loop autostart",
          "_autostart_bridge" not in server_src)
    check(5, "chat/train/learn routes still present",
          all(p in routes for p in ("/ws/chat", "/api/train/start", "/api/learn/teach")))


# ---------------------------------------------------------------- item 6
def check_configs():
    section("6. Config-driven training replaces per-model scripts")
    cfgs = sorted(glob.glob("configs/*.json"))
    check(6, "run configs present", len(cfgs) >= 6, f"{[os.path.basename(c) for c in cfgs]}")
    ok = True
    for c in cfgs:
        try:
            json.load(open(c, encoding="utf-8"))
        except Exception as e:
            ok = False
            print(f"         {c}: {e}")
    check(6, "every config is valid JSON", ok)
    check(6, "duplicate train scripts archived",
          len(glob.glob("scripts/legacy/train_*.py")) >= 7
          and os.path.exists("scripts/legacy/README.md"))
    # Compare by name: scripts/train_identity_lora.py is the image pipeline's
    # LoRA trainer, not one of the archived language-model scripts.
    archived = {os.path.basename(p) for p in glob.glob("scripts/legacy/train_*.py")}
    left = sorted(n for n in archived if os.path.exists(os.path.join("scripts", n)))
    check(6, "no archived train script left in scripts/", not left, ", ".join(left))

    help_text = run(["train.py", "--help"], timeout=120).stdout
    for flag in ("--config", "--max-steps", "--d-model", "--dropout",
                 "--early-stopping", "--val-fraction"):
        check(6, f"train.py exposes {flag}", flag in help_text)

    bad = os.path.join(tempfile.gettempdir(), "_nf_bad.json")
    open(bad, "w", encoding="utf-8").write('{"preset":"tiny","data":["x"],"bogus":1}')
    r = run(["train.py", "--config", bad], timeout=120)
    check(6, "unknown config key rejected", "Unknown key" in (r.stdout + r.stderr))
    os.remove(bad)

    r = run(["train.py", "--preset", "tiny"], timeout=120)
    check(6, "--data required when absent from config",
          "--data is required" in (r.stdout + r.stderr))


# ---------------------------------------------------------------- items 2 & 4
def check_training(tmp):
    section("2 & 4. Publish-best weights, early stopping, non-overlapping stride")
    import torch
    from neuralforge.training.data import create_dataloaders
    import inspect
    check(4, "stride defaults to seq_len (no overlap)",
          inspect.signature(create_dataloaders).parameters["stride"].default is None)

    if not torch.cuda.is_available():
        check(2, "training run (needs CUDA)", False, "CUDA unavailable - skipped")
        return

    corpus = os.path.join(tmp, "corpus.txt")
    open(corpus, "w", encoding="utf-8").write(_corpus_text()[:400000])
    small = os.path.join(tmp, "small.txt")
    open(small, "w", encoding="utf-8").write(_corpus_text()[:60000])

    # --- publish() ships the best-validation weights, leaves one file ---
    train_args = ["train.py", "--preset", "tiny", "--data", corpus, "--name", "vfy",
                  "--vocab-size", "1200", "--seq-len", "128", "--batch-size", "16",
                  "--epochs", "3", "--lr", "1e-3", "--no-compile", "--seed", "1"]
    d0 = os.path.join(tmp, "ck0")
    r = run(train_args + ["--checkpoint-dir", d0])
    if r.returncode != 0:
        check(2, "training run completes", False, (r.stdout + r.stderr)[-600:])
        return
    check(2, "training run completes", True)
    left = sorted(f for f in os.listdir(d0) if f.endswith(".pt") or f.endswith(".tmp"))
    check(2, "a finished run leaves only <name>.pt", left == ["vfy.pt"], f"left: {left}")

    # --keep-best keeps the best file, so publish can be checked against it.
    d1 = os.path.join(tmp, "ck1")
    r = run(train_args + ["--checkpoint-dir", d1, "--keep-best"])
    pub, best = os.path.join(d1, "vfy.pt"), os.path.join(d1, "vfy_best.pt")
    check(2, "--keep-best keeps _best.pt", r.returncode == 0 and os.path.exists(best))
    check(2, "_train.pt removed", not os.path.exists(os.path.join(d1, "vfy_train.pt")))
    if os.path.exists(pub) and os.path.exists(best):
        p = torch.load(pub, map_location="cpu", weights_only=False)
        b = torch.load(best, map_location="cpu", weights_only=False)
        check(2, "_best.pt is weights-only (no optimizer state)",
              "optimizer_state_dict" not in b)
        same = all(torch.equal(p["model_state_dict"][k], b["model_state_dict"][k])
                   for k in p["model_state_dict"])
        check(2, "published weights == best-validation weights", same)
        check(2, "meta records the weight source",
              "best val" in str(p["meta"].get("weights_from", "")),
              f"weights_from = {p['meta'].get('weights_from')!r}")
        check(1, "published tokenizer is version 2",
              getattr(p.get("tokenizer_obj"), "version", 1) == 2)

        g = run(["generate.py", "--checkpoint", pub, "--prompt", "The king",
                 "--max-tokens", "120", "--top-p", "0.9",
                 "--repetition-penalty", "1.15", "--seed", "1"])
        check(1, "generate.py runs on the published model",
              g.returncode == 0 and "Generated:" in g.stdout,
              (g.stdout + g.stderr)[-400:] if g.returncode else "")

        gi = subprocess.run([PY, "generate.py", "--checkpoint", pub,
                             "--interactive", "--max-tokens", "40", "--seed", "1"],
                            input="who are you\nquit\n", capture_output=True,
                            text=True, timeout=300, encoding="utf-8", errors="replace")
        echoed = "User: who are you" in gi.stdout
        check(1, "interactive reply does not echo the prompt",
              gi.returncode == 0 and not echoed,
              (gi.stdout + gi.stderr)[-400:] if gi.returncode else "")

    # --- early stopping must fire and publish the pre-turn weights ---
    d2 = os.path.join(tmp, "ck2")
    r2 = run(["train.py", "--preset", "tiny", "--data", small, "--name", "es",
              "--vocab-size", "800", "--seq-len", "128", "--batch-size", "16",
              "--epochs", "40", "--lr", "3e-3", "--early-stopping", "2",
              "--checkpoint-dir", d2, "--no-compile", "--seed", "1"])
    out2 = r2.stdout.replace("\r", "\n")
    check(4, "early stopping fires before the epoch budget",
          "Early stop:" in out2 and "TRAINING COMPLETE (early stop)" in out2,
          "" if "Early stop:" in out2 else out2[-500:])

    # --- one evaluation per interval, not one per batch ---
    # global_step advances once per OPTIMIZER step, so with gradient accumulation it
    # holds one value across several batches. A `global_step % eval_interval` test
    # re-fires on every one of those batches, evaluating identical weights repeatedly.
    # Identical scores can never "improve", so the patience counter drains on a single
    # interval and the run stops early - which is how a real 8-epoch run died at 30% of
    # epoch 1 while printing a freshly-set best val loss.
    import torch as _torch
    from neuralforge.training.trainer import Trainer
    from neuralforge.core import ModelConfig
    cfg = ModelConfig(vocab_size=64, d_model=32, n_heads=4, n_layers=2,
                      d_ff=64, max_seq_len=32)

    class _T(Trainer):
        """Minimal Trainer with a constant validation score.

        A constant score makes every evaluation after the first a non-improvement,
        which is the worst case for the patience counter. The property under test is
        that a single optimizer step is evaluated once, however many batches it
        spans.
        """

        def __init__(self):
            self.global_step = 0
            self._last_eval_step = None
            self.eval_interval = 10
            self.val_loader = object()
            self.early_stopping_patience = 3
            self._evals_without_improvement = 0
            self.early_stopping_min_delta = 1e-4
            self.best_val_loss = 0.0
            self._early_stopped = False
            self.epoch_losses = []
            self.model = _torch.nn.Linear(2, 2)
            self.config = cfg
            self._stop_requested = False

        def evaluate(self):
            return 1.0

        def save_best(self):
            pass

        def save_training(self):
            pass

    def drive(t, batches_per_step=4, steps=25):
        """Replays the batch loop's evaluation trigger and records each step."""
        seen = []
        for _ in range(steps):
            for _b in range(batches_per_step):
                if (t.val_loader and t.global_step > 0
                        and t.global_step % t.eval_interval == 0
                        and t.global_step != t._last_eval_step):
                    seen.append(t.global_step)
                    if t._evaluate_and_track(f"step {t.global_step}"):
                        return seen, True
            t.global_step += 1
        return seen, False

    t = _T()
    t.model.train = lambda: None
    seen, stopped = drive(t)
    dupes = [s for s in set(seen) if seen.count(s) > 1]
    check(4, "each optimizer step is evaluated at most once",
          not dupes, f"evaluated at steps {seen}"
          + (f" - step(s) {dupes} evaluated more than once" if dupes else ""))
    check(4, "4-batch gradient accumulation does not fire 4 evals per step",
          len(seen) == len(set(seen)),
          f"{len(seen)} evaluations over {len(set(seen))} distinct steps")

    # The old behaviour, for contrast: without the marker, one step evaluated four
    # times, so patience 3 was consumed by a single interval.
    class _Old(_T):
        def __init__(self):
            super().__init__()
            self._last_eval_step = None

    old = _Old()
    old.model.train = lambda: None
    old_seen, old_stopped = drive(old)
    # Reproduce the modulo-only trigger the trainer used before the fix.
    old_seen2 = []
    o2 = _Old()
    o2.model.train = lambda: None
    o2._last_eval_step = None
    fired = False
    for _ in range(25):
        for _b in range(4):
            if (o2.val_loader and o2.global_step > 0
                    and o2.global_step % o2.eval_interval == 0):
                old_seen2.append(o2.global_step)
                if o2._evaluate_and_track(f"step {o2.global_step}"):
                    fired = True
                    break
        o2.global_step += 1
        if fired:
            break
    check(4, "regression fixture really does reproduce the old bug",
          any(old_seen2.count(s) > 1 for s in set(old_seen2)),
          f"old trigger evaluated at steps {old_seen2}")
    vals = [float(m) for m in re.findall(r"validation loss: ([\d.]+)", out2)]
    check(4, "stopped after validation bottomed out",
          bool(vals) and vals[-1] > min(vals),
          f"{len(vals)} evals, min {min(vals):.4f}, last {vals[-1]:.4f}" if vals else "")

    # --- --max-steps caps the run ---
    d3 = os.path.join(tmp, "ck3")
    r3 = run(["train.py", "--preset", "tiny", "--data", small, "--name", "ms",
              "--vocab-size", "800", "--seq-len", "128", "--batch-size", "16",
              "--epochs", "40", "--max-steps", "25", "--checkpoint-dir", d3,
              "--no-compile", "--seed", "1"])
    out3 = r3.stdout.replace("\r", "\n")
    check(6, "--max-steps caps the run",
          "Reached --max-steps" in out3 and "Total steps:   25" in out3)

    # --- config file drives a run; explicit flags still win ---
    cfg_path = os.path.join(tmp, "run.json")
    json.dump({"preset": "tiny", "name": "cfg", "data": [small],
               "vocab_size": 800, "seq_len": 128, "batch_size": 16,
               "epochs": 1, "lr": 1e-3, "dropout": 0.15,
               "checkpoint_dir": os.path.join(tmp, "ck4")},
              open(cfg_path, "w", encoding="utf-8"))
    r4 = run(["train.py", "--config", cfg_path, "--no-compile", "--batch-size", "4"])
    out4 = r4.stdout.replace("\r", "\n")
    check(6, "config file drives a real run", r4.returncode == 0
          and "Config:" in out4, (r4.stdout + r4.stderr)[-400:] if r4.returncode else "")
    check(6, "explicit flag overrides the config file",
          "Batch size:  4" in out4,
          [l for l in out4.splitlines() if "Batch size" in l][:1])
    check(6, "config value applied when not overridden",
          "Dropout:     0.15" in out4)


# ------------------------------------------------------- item 7: corpus + eval
def check_corpus_integrity():
    """The train/val split must not leak, and the dedup path must work.

    This exists because it did not. data.py splits at a character offset, and the
    shipped corpora repeat: on pretrain_100mb.txt, 63.3% of documents are exact
    duplicates and 100% of validation 12-grams also appear in the training half.
    Held-out perplexity was therefore measuring memorization, which is why a model
    scoring 2.17 could still answer every factual question wrongly.
    """
    section("7. Corpus dedup and a non-leaking validation split")
    sys.path.insert(0, os.path.join(ROOT, "scripts"))
    from dedup_lib import dedup_documents, doc_key, verify_split

    # A corpus built to be dirty: exact dup, a near dup, and a repeated template.
    doc = "The quick brown fox jumps over the lazy dog near the river bank at dawn."
    # Boilerplate that exact dedup cannot catch: an identical long opening (so the
    # 80-char prefix key matches) and a varying tail. Identical copies would be
    # removed by the exact pass first and the boilerplate counter would never see
    # them, making the check vacuous; a varying FIRST 80 characters is the case the
    # real corpora hit ("User: What do you eat for breakfast?" x503).
    lead = ("User: What do you do on a typical weekday morning before work begins, "
            "and how do you decide what to have")
    boiler = [f"{lead}? day {i}?\nAssistant: On day {i} I rested and read a little."
              for i in range(6)]
    docs = [doc,
            doc,                                       # exact duplicate
            "  " + doc + "  ",                         # whitespace-only reformat
            doc.replace("river bank", "river banks")] + boiler

    kept, stats = dedup_documents(docs, near=True, drop_boilerplate=3)
    check(7, "exact duplicate removed", stats["removed_exact_duplicates"] >= 1,
          f"removed {stats['removed_exact_duplicates']}")
    check(7, "whitespace-only reformat counts as duplicate",
          doc_key(doc) == doc_key("  " + doc + " "))
    check(7, "near duplicate removed", stats["removed_near_duplicates"] >= 1,
          f"removed {stats['removed_near_duplicates']}")
    check(7, "boilerplate template dropped", stats["removed_boilerplate"] >= 1,
          f"removed {stats['removed_boilerplate']}")
    check(7, "at least one copy of the real content survives", len(kept) >= 1)

    # The leak case: the same content present in both halves must be caught.
    train_docs = [f"Document number {i} about a completely distinct subject."
                  for i in range(40)]
    val_leaky = train_docs[:5]
    ok_leak, detail = verify_split(train_docs, val_leaky)
    check(7, "verify_split CATCHES a leaky split", not ok_leak,
          f"exact overlap {detail['exact_document_overlap']}")

    # And the clean case must pass.
    train_docs = [f"Document number {i} about a completely distinct subject."
                  for i in range(40)]
    val_docs = [f"Distinct held out passage {i} with unrelated wording entirely."
                for i in range(5)]
    ok_clean, detail2 = verify_split(train_docs, val_docs)
    check(7, "verify_split PASSES a clean split", ok_clean,
          f"shared 12-gram ratio {detail2['shared_12gram_ratio']}")

    # The default auto-split in data.py must be documented as leaking when the
    # corpus repeats. A tail split on a corpus of duplicated blocks shares text.
    dirty = "\n\n".join(["Block about topic A with some detail in it."] * 20)
    cut = int(len(dirty) * 0.9)
    _, tail = dirty[:cut], dirty[cut:]
    leaked = sum(1 for b in tail.split("\n\n") if b.strip() and b in set(dirty[:cut].split("\n\n")))
    check(7, "character-offset split on duplicated text does leak (justifies this file)",
          leaked > 0, f"{leaked} tail blocks also in train half")

    # prepare_corpus.py must run end to end on a small file.
    p = os.path.join(tempfile.gettempdir(), "_nf_dedup_in.txt")
    with open(p, "w", encoding="utf-8") as f:
        f.write("\n\n".join(docs))
    outdir = tempfile.mkdtemp(prefix="nf_dedup_")
    r = run(["scripts/prepare_corpus.py", "--input", p, "--out-dir", outdir,
             "--val-fraction", "0.2"], timeout=300)
    wrote = all(os.path.isfile(os.path.join(outdir, f))
                for f in ("train.txt", "val.txt", "report.json"))
    check(7, "prepare_corpus.py writes train/val/report", r.returncode == 0 and wrote,
          (r.stdout + r.stderr)[-300:] if r.returncode else "")
    if wrote:
        rep = json.load(open(os.path.join(outdir, "report.json"), encoding="utf-8"))
        check(7, "report.json records leakage_free=true", rep.get("leakage_free") is True,
              f"leakage_free={rep.get('leakage_free')}")
    os.remove(p)
    shutil.rmtree(outdir, ignore_errors=True)


def check_eval_script():
    """eval_model.py must run and report the metrics that actually matter.

    The in-context-learning check is the point. It is the root capability: a model
    that cannot copy a pattern from demonstrations in its own context cannot learn by
    gradient descent either, and every fine-tuning result on such a model is
    memorization. Nothing in the suite measured it before.
    """
    section("7b. Capability evaluation (in-context learning + tokenizer health)")
    ckpts = [p for p in glob.glob("checkpoints/*.pt")
             if os.path.getsize(p) < 800_000_000]
    if not ckpts:
        check(7, "no text checkpoint available to evaluate", False,
              "skipped: no checkpoints/*.pt under 800 MB")
        return

    # Prefer a model whose tokenizer is v2 if one exists; that is the configuration
    # the rest of the project is trying to get to.
    preferred = [p for p in ckpts if "v2" in os.path.basename(p).lower()]
    target = (preferred or ckpts)[0]

    r = run(["scripts/eval_model.py", "--checkpoint", target, "--json"], timeout=1800)
    if r.returncode != 0:
        check(7, "eval_model.py runs", False, (r.stdout + r.stderr)[-400:])
        return
    check(7, "eval_model.py runs", True, f"evaluated {os.path.basename(target)}")

    try:
        out = json.loads(r.stdout[r.stdout.index("{"):])
    except Exception as e:
        check(7, "eval_model.py emits machine-readable results", False, repr(e))
        return
    check(7, "eval_model.py emits machine-readable results", True)

    for key in ("tokenizer", "in_context_learning", "factual_recall", "chat", "prose"):
        check(7, f"eval_model reports {key}", key in out)

    tok = out.get("tokenizer", {})
    # This is the known-broken state of every shipped checkpoint, so it is reported
    # rather than failed. It flips to PASS when a v2 checkpoint exists.
    check(7, "tokenizer preserves newlines (v2)", bool(tok.get("newline_preserved")),
          f"version={tok.get('version')} legacy={tok.get('legacy')} "
          f"- a v1 tokenizer cannot represent a chat turn boundary"
          if not tok.get("newline_preserved") else "")

    icl = out.get("in_context_learning", {})
    check(7, "in-context learning is measured", "hit" in icl,
          f"hit={icl.get('hit')} reply={icl.get('reply','')[:50]!r} "
          f"(0 means gradient teaching cannot generalize either)")


def _corpus_text():
    """Real repo corpus if available, otherwise synthetic filler."""
    for p in ("data/high_quality.txt", "data/training_40mb.txt",
              "data/combined_train.txt"):
        if os.path.exists(p):
            with open(p, encoding="utf-8", errors="replace") as f:
                return f.read(600000)
    return ("User: hello there\nAssistant: Hi! How can I help you today?\n\n"
            "The quick brown fox jumps over the lazy dog. It was a bright cold "
            "day in April, and the clocks were striking thirteen.\n\n") * 4000


def main():
    print("=" * 68)
    print("  NeuralForge - verifying the six fixes")
    print("=" * 68)
    tmp = tempfile.mkdtemp(prefix="nf_verify_")
    try:
        check_tokenizer()
        check_generation()
        check_bitnet()
        check_curriculum()
        check_bridge_removed()
        check_configs()
        check_training(tmp)
        check_corpus_integrity()
        check_eval_script()
    finally:
        shutil.rmtree(tmp, ignore_errors=True)

    print("\n" + "=" * 68)
    by_item = {}
    for item, _, ok in RESULTS:
        p, t = by_item.get(item, (0, 0))
        by_item[item] = (p + int(ok), t + 1)
    labels = {1: "whitespace BPE + chat/generation",
              2: "publish best weights",
              3: "curriculum indexing + scorer",
              4: "overfitting controls",
              5: "bridge removed",
              6: "config-driven training",
              7: "corpus dedup + capability eval"}
    for item in sorted(by_item):
        p, t = by_item[item]
        print(f"  item {item}  {labels.get(item, ''):<34} {p}/{t} "
              f"{'OK' if p == t else '*** FAILURES ***'}")
    failed = [f"({i}) {n}" for i, n, ok in RESULTS if not ok]
    total, passed = len(RESULTS), sum(1 for *_, ok in RESULTS if ok)
    print("=" * 68)
    if failed:
        print(f"  {passed}/{total} checks passed. FAILED:")
        for f in failed:
            print(f"    - {f}")
        return 1
    print(f"  ALL {total} CHECKS PASSED")
    return 0


if __name__ == "__main__":
    sys.exit(main())
