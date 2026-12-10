"""Watch a training run: overall percentage, ETA, loss curve.

    python scripts/watch_training.py
    python scripts/watch_training.py --log data/train_v2_log.txt --watch

The trainer's own dashboard prints a percentage per EPOCH, which resets to 0.0% and
stays there for hours on an 8-epoch run. That reads like a stall when it is not one.
This reads the log and reports the real figure across the whole run.

  OVERALL  43.2%   epoch 4/8   epoch 44.0%   ETA 3h 12m
  loss 6.94 -> 5.31 (best 5.28 @ step 12400)   tok/s 4,455   GPU 98% 8200MB 78C

Training progress is inferred from the log, so it works for any run launched with
Tee-Object. --watch polls until the run ends.
"""
from __future__ import annotations

import argparse
import os
import re
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(errors="replace")

# "  Epoch  1/8 | [##---...]   7.2% | Loss: 6.9496 | LR: 7.2e-05 | 4,458 tok/s | GPU: 98% 8200/12288MB 78C | ETA: 6h 44m"
# tok/s is printed with a thousands separator ("4,547 tok/s"), so the numeric
# group has to accept commas - without them the pattern silently fails to match and
# the monitor reports nothing rather than reporting wrong.
BATCH = re.compile(
    r"Epoch\s+(\d+)/(\d+)\s*\|.*?([\d.]+)%\s*\|.*?Loss:\s*([\d.]+)"
    r".*?([\d,.]+)\s*tok/s\s*\|.*?GPU:\s*(\d+)%\s*(\d+)/(\d+)MB\s*(\d+)C"
    r".*?ETA:\s*(\S+)"
)
# "  >> step 400 validation loss: 5.2831  *best*"
VAL = re.compile(r"step\s+(\d+)\s+validation loss:\s*([\d.]+)")
START = re.compile(r"Batches:\s*(\d+)\s+per epoch")
EPOCHS = re.compile(r"Epochs:\s*(\d+)")
INIT_VAL = re.compile(r"validation loss:\s*([\d.]+)")


def read_text(path):
    """Read a log written by train.py, detecting UTF-16 from Tee-Object.

    PowerShell's Tee-Object defaults to UTF-16LE, so every other character is a NUL
    and a naive utf-8 read yields strings with embedded '\\x00' that match nothing.
    The BOM is checked first, then a NUL in the first bytes as the fallback.
    """
    with open(path, "rb") as f:
        head = f.read(4096)
    if head[:2] in (b"\xff\xfe", b"\xfe\xff"):
        enc = "utf-16"
    elif b"\x00" in head[:512]:
        enc = "utf-16-le"
    else:
        enc = "utf-8"
    with open(path, encoding=enc, errors="replace") as f:
        return f.read()


def parse(path):
    """Return the latest state visible in the log."""
    st = {"batch": None, "vals": [], "batches": None, "epochs": None,
          "init_val": None, "lines": 0}
    try:
        text = read_text(path)
    except FileNotFoundError:
        return None
    for line in text.splitlines():
        st["lines"] += 1
        m = START.search(line)
        if m:
            st["batches"] = int(m.group(1))
        m = EPOCHS.search(line)
        if m:
            st["epochs"] = int(m.group(1))
        m = VAL.search(line)
        if m:
            st["vals"].append((int(m.group(1)), float(m.group(2))))
        m = BATCH.search(line)
        if m:
            st["batch"] = {
                "epoch": int(m.group(1)), "epochs": int(m.group(2)),
                "pct": float(m.group(3)), "loss": float(m.group(4)),
                "tok_s": int(float(m.group(5).replace(",", ""))), "gpu": int(m.group(6)),
                "mem_used": int(m.group(7)), "mem_tot": int(m.group(8)),
                "temp": int(m.group(9)), "eta": m.group(10),
            }
        m = INIT_VAL.search(line)
        if m and not st["vals"]:
            st["init_val"] = float(m.group(1))
    return st


def fmt_eta(txt):
    return txt if txt else "?"


def show(path, st, log_mtime):
    if not st or not st["batch"]:
        age = (time.time() - log_mtime) if log_mtime else 0
        print(f"  waiting for the first batch line...  (log idle {age:.0f}s)")
        return False

    b = st["batch"]
    n_ep, tot_ep = b["epoch"], b["epochs"]
    # Overall = completed epochs + this epoch's fraction.
    overall = ((n_ep - 1) + b["pct"] / 100.0) / tot_ep * 100.0

    print(f"  OVERALL  {overall:5.1f}%   epoch {n_ep}/{tot_ep}"
          f"   epoch {b['pct']:5.1f}%   ETA {fmt_eta(b['eta'])}")

    loss = f"loss {b['loss']:.4f}"
    if st["vals"]:
        steps = [s for s, _ in st["vals"]]
        vls = [v for _, v in st["vals"]]
        best_v, best_s = min(vls), steps[vls.index(min(vls))]
        first = vls[0]
        arrow = "->" if vls[-1] < first else "<-"
        loss += (f"   val {first:.3f} {arrow} {vls[-1]:.3f}"
                 f"   best {best_v:.3f} @ step {best_s}")
    if st["init_val"]:
        loss += f"   (step 0: {st['init_val']:.3f})"
    print(f"          {loss}")
    print(f"          {b['tok_s']:,} tok/s   GPU {b['gpu']}%   "
          f"{b['mem_used']}/{b['mem_tot']}MB   {b['temp']}C")
    return True


def curve(st, width=48):
    """Sparkline of validation loss, from the distinct points only.

    The log repeats identical validation lines (a re-read of the same buffered
    block shows up twice), so de-duplicate consecutive equal values before drawing -
    otherwise a flat line renders as noise.
    """
    vals = []
    for _, v in st["vals"]:
        if not vals or v != vals[-1]:
            vals.append(v)
    if len(vals) < 2:
        if len(vals) == 1:
            return f"          val loss {vals[0]:.4f} (one point so far)"
        return ""
    lo, hi = min(vals), max(vals)
    rng = (hi - lo) or 1.0
    blocks = "▁▂▃▄▅▆▇█"
    chars = "".join(blocks[min(len(blocks) - 1,
                               int((v - lo) / rng * (len(blocks) - 1)))]
                    for v in vals[-width:])
    direction = "falling" if vals[-1] < vals[0] else "flat/rising"
    return (f"          val loss {chars}  {lo:.3f}->{hi:.3f} "
            f"{direction}, {len(vals)} evals")


def main():
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--log", default="data/train_v2_log.txt",
                    help="log file written by train.py (via Tee-Object)")
    ap.add_argument("--watch", action="store_true",
                    help="keep polling until the run finishes")
    ap.add_argument("--interval", type=float, default=30.0,
                    help="seconds between polls with --watch")
    a = ap.parse_args()

    if not os.path.isfile(a.log):
        print(f"no log at {a.log}")
        return 1

    while True:
        st = parse(a.log)
        try:
            mtime = os.path.getmtime(a.log)
        except OSError:
            mtime = None
        if hasattr(sys.stdout, "isatty") and sys.stdout.isatty():
            print("\033[2J\033[H", end="")
        print("=" * 72)
        print(f"  {a.log}")
        print("=" * 72)
        alive = show(a.log, st, mtime)
        if st:
            c = curve(st)
            if c:
                print(c)

        # A finished run stops producing batches; treat a stale log as done.
        idle = (time.time() - mtime) if mtime else 0
        if alive and idle > 300:
            print(f"\n  log has been idle {idle/60:.0f} min - run is likely finished")
            break

        if not a.watch:
            print(f"\n  (use --watch to keep polling)")
            break
        print(f"\n  log idle {idle:.0f}s   refreshing every {a.interval:.0f}s")
        time.sleep(a.interval)


if __name__ == "__main__":
    sys.exit(main())