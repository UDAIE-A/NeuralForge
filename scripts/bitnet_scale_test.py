"""Does the BitNet ternary gap close as data and model size grow?

Runs matched dense-vs-ternary pairs across a data x model grid. Every run gets the
SAME optimisation budget (steps, batch, seq len, LR, seed) and the SAME corpus
content - only the quantity and the model change - so the reported gap
    gap = val_loss(dense) - val_loss(ternary)
isolates the one variable that differs between the two halves of each pair.

A positive gap means dense wins. The interesting question is not whether the gap
exists (it must, 1.58-bit weights carry less information) but whether it SHRINKS
with scale, which is the premise b1.58 is built on.

usage:
    python scripts/bitnet_scale_test.py                # full grid
    python scripts/bitnet_scale_test.py --steps 1500   # quicker
    python scripts/bitnet_scale_test.py --only tiny    # one model size
"""

import argparse
import json
import os
import re
import subprocess
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# Prefix-truncations of one corpus, so content is identical across levels and only
# the quantity moves. Sizes in characters; None means the whole source file.
# dfull exists because at ~15k steps a small model sees ~115M tokens, and slicing to
# 2.5M chars would be ~230 epochs over the same text - pure memorisation, which is
# what made the d25/d250 cells uninformative.
DATA_LEVELS = [("d25", 25_000), ("d250", 250_000), ("d2500", 2_500_000),
               ("dfull", None)]
MODELS = [("tiny", {}), ("small", {})]


def build_corpus(source, out_dir, levels=None):
    """Write the truncated corpora. One source file keeps the data axis clean."""
    os.makedirs(out_dir, exist_ok=True)
    with open(source, encoding="utf-8") as f:
        text = f.read()
    paths = {}
    for name, n in DATA_LEVELS:
        if levels and name not in levels:
            continue
        p = os.path.join(out_dir, f"{name}.txt")
        with open(p, "w", encoding="utf-8") as f:
            f.write(text if n is None else text[:min(n, len(text))])
        paths[name] = p
    return paths


def run_one(model, data_path, quantize, steps, seed, lr, out_dir, tag, seq_len, batch):
    name = f"{tag}_s{seed}_{'tern' if quantize else 'dense'}"
    ckpt_dir = os.path.join(out_dir, tag)
    cmd = [
        sys.executable, os.path.join(ROOT, "train.py"),
        "--preset", model, "--data", data_path,
        "--vocab-size", "8000", "--seq-len", str(seq_len),
        "--batch-size", str(batch),
        "--epochs", "100000", "--max-steps", str(steps), "--lr", str(lr),
        "--seed", str(seed), "--checkpoint-dir", ckpt_dir, "--name", name,
        "--no-compile",           # compile can interact with the quantiser; keep eager
    ]
    if quantize:
        cmd.append("--quantize")
    t0 = time.perf_counter()
    proc = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True)
    dt = time.perf_counter() - t0
    out = proc.stdout + proc.stderr
    if proc.returncode != 0 or "Best val loss" not in out:
        tail = "\n".join(out.strip().splitlines()[-12:])
        return {"error": tail, "secs": dt}
    # Tolerant parsing. The progress bar rewrites its line with \r, so a summary
    # number can end up sharing a line with other output - hence \s* and a character
    # class that also accepts exponent notation.
    def grab(pat):
        m = re.search(pat, out)
        return float(m.group(1).replace(",", "")) if m else None

    # "Parameters: 1.95M" - the suffix carries the scale, so capture it rather than
    # reading 1.95 and then dividing by 1e6 (which printed 0.00M).
    pm = re.search(r"Parameters:\s*([0-9.]+)\s*([MK]?)", out)
    params = float(pm.group(1)) * (1e6 if pm.group(2) == "M" else
                                   1e3 if pm.group(2) == "K" else 1) if pm else None

    r = {
        "val": grab(r"Best val loss:\s*([0-9.eE+-]+)"),
        "train": grab(r"Final loss:\s*([0-9.eE+-]+)"),
        "params": params,
        "steps": grab(r"Total steps:\s*([0-9]+)"),
        "secs": dt,
    }
    import math
    if r["val"] is not None and not math.isfinite(r["val"]):
        # best-val starts at inf and is only replaced once an evaluation runs
        # (every eval_interval steps, plus once per epoch). A run shorter than one
        # eval interval on a large corpus never gets there, so this means "too few
        # steps to evaluate", NOT "the model diverged".
        r["error"] = (f"best val loss is {r['val']} - no evaluation ran. "
                      f"eval_interval is 500 steps and steps={r['steps']}; "
                      f"raise --steps so at least one evaluation lands.")
    if r["val"] is None or r["train"] is None:
        keep = [ln for ln in out.splitlines()
                if "val loss" in ln or "Final loss" in ln or "Total steps" in ln]
        r.setdefault("error", "could not parse summary line; raw:\n"
                      + "\n".join(repr(ln) for ln in keep[-8:]))
    return r


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=3000)
    ap.add_argument("--seed", type=int, default=1234)
    ap.add_argument("--seeds", default=None,
                    help="comma-separated seeds; repeat every cell with each and "
                         "report mean +/- std. A single seed cannot resolve a "
                         "1-2%% val-loss gap, which is the size of the effect here.")
    ap.add_argument("--lr", type=float, default=6e-4)
    ap.add_argument("--seq-len", type=int, default=256)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--only", default=None, help="run only this model size")
    ap.add_argument("--levels", default=None,
                    help="comma-separated data levels to run, e.g. dfull. "
                         f"Available: {[n for n, _ in DATA_LEVELS]}")
    ap.add_argument("--source", default=os.path.join(ROOT, "data", "combined_corpus.txt"))
    ap.add_argument("--out", default=os.path.join(ROOT, "runs", "bitnet_scale"))
    a = ap.parse_args()

    models = [m for m in MODELS if a.only is None or m[0] == a.only]
    levels = set(a.levels.split(",")) if a.levels else None
    active = [(n, s) for n, s in DATA_LEVELS if not levels or n in levels]
    paths = build_corpus(a.source, os.path.join(ROOT, "data", "scale"), levels)
    seeds = ([int(s) for s in a.seeds.split(",")] if a.seeds else [a.seed])
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(errors="replace")

    results = {}
    total = len(models) * len(active) * 2 * len(seeds)
    done = 0
    tok_per_run = a.steps * a.batch_size * a.seq_len
    print(f"grid: {len(models)} models x {len(active)} data levels x 2 "
          f"x {len(seeds)} seed(s) = {total} runs, {a.steps} steps each")
    print(f"tokens per run: {tok_per_run/1e6:.1f}M")
    print(f"source: {a.source}\n")
    for model, _ in models:
        for dname, _ in active:
            tag = f"{model}_{dname}"
            for seed in seeds:
                for quant in (False, True):
                    done += 1
                    print(f"[{done}/{total}] {tag} s{seed} "
                          f"{'ternary' if quant else 'dense  '} ...", flush=True)
                    r = run_one(model, paths[dname], quant, a.steps, seed, a.lr,
                                a.out, tag, a.seq_len, a.batch_size)
                    r["model"], r["data"], r["seed"] = model, dname, seed
                    key = "tern" if quant else "dense"
                    results.setdefault(tag, {}).setdefault(key, []).append(r)
                    if "error" in r or r.get("val") is None:
                        print(f"          PROBLEM after {r['secs']:.0f}s")
                        print("          " + r["error"].replace("\n", "\n          ")[:1200])
                    else:
                        print(f"          val {r['val']:.4f}  train {r['train']:.4f}  "
                              f"{r['secs']:.0f}s", flush=True)

    json.dump(results, open(os.path.join(a.out, "results.json"), "w"), indent=2)

    print("\n" + "=" * 84)
    print(f"  BitNet comparison - {a.steps} steps/run, lr {a.lr}, "
          f"seq {a.seq_len} x batch {a.batch_size}, seeds {seeds}")
    print("=" * 84)
    print(f"{'model':>7} {'data':>6} {'params':>9} {'dense val':>18} {'tern val':>18} "
          f"{'gap (mean+-sd)':>18} {'tok/par':>8}")
    print("-" * 84)
    for model, _ in models:
        for dname, _ in active:
            tag = f"{model}_{dname}"
            r = results.get(tag, {})
            dv = [x["val"] for x in r.get("dense", []) if x.get("val") is not None]
            tv = [x["val"] for x in r.get("tern", []) if x.get("val") is not None]
            if not dv or not tv:
                print(f"{model:>7} {dname:>6} {'-':>9} {'n/a':>18} {'n/a':>18} "
                      f"{'-':>18} {'-':>8}")
                continue
            import statistics as st
            params = r["dense"][0].get("params") or 0
            dmean, tmean = st.mean(dv), st.mean(tv)
            dsd = st.stdev(dv) if len(dv) > 1 else 0.0
            tsd = st.stdev(tv) if len(tv) > 1 else 0.0
            gmean = dmean - tmean
            gsd = st.stdev([a_ - b_ for a_, b_ in zip(dv, tv)]) if min(len(dv), len(tv)) > 1 else 0.0
            tpp = tok_per_run / params if params else 0
            print(f"{model:>7} {dname:>6} {params/1e6:8.2f}M "
                  f"{dmean:11.4f}+-{dsd:5.4f} {tmean:11.4f}+-{tsd:5.4f} "
                  f"{gmean:+9.4f}+-{gsd:5.4f} {tpp:8.1f}")
    print("-" * 84)
    # gap = dense_val - ternary_val, and LOWER val is better. So a POSITIVE gap means
    # ternary has the lower loss and therefore wins. (This line previously said the
    # opposite, which inverted every conclusion drawn from the table.)
    print("gap = dense val - ternary val. POSITIVE means TERNARY wins (lower val).")
    if len(seeds) == 1:
        print("ONE SEED: the +- is 0.00 by construction. Differences below a few "
              "percent are not resolvable - add seeds.")
    else:
        print("std is across seeds. If the gap's std overlaps zero, the two are "
              "indistinguishable at this training budget.")


if __name__ == "__main__":
    main()