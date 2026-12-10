"""A visible progress bar for long-running scripts, and a record of what ran.

Every long job in this project so far has printed a line every 20 seconds at best, and some printed
nothing for minutes while a model loaded. That is how "is it stuck?" becomes a question with no answer
except asking. This fixes the reporting without touching what the jobs compute:

    with progress("label the photos", total=205) as bar:
        for p in photos:
            ...
            bar.tick(f"labelling {p.name}")

What it gives, by default:
  * one rewritten line: a filled bar, the percentage, the item, and elapsed/ETA
  * a final line with the real elapsed time and rate
  * a JSON record appended to outputs/progress/runs.jsonl, so "what did you actually run, on what,
    how long did it take, did it finish" is answerable later without scrolling a terminal

And it degrades when it has to: if stdout is not a TTY (piped to a file, captured by a tool) it still
writes the JSON record and prints a line every 10% so there is evidence of life, but it stops trying
to redraw in place. No ANSI escapes into a log file.

The HUD, when there is a terminal:
    [####################################      ]  82%  168/205  labelling photo_0171.jpg  1m12s elapsed, ETA 18s
"""
from __future__ import annotations

import json
import os
import sys
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Iterator

ROOT = Path(__file__).resolve().parent.parent
LOG = ROOT / "outputs" / "progress" / "runs.jsonl"
WIDTH = 40


def _tty() -> bool:
    try:
        return sys.stdout.isatty() and os.environ.get("TERM") != "dumb"
    except Exception:
        return False


def _fmt(sec: float) -> str:
    sec = int(max(0, sec))
    if sec < 60:
        return f"{sec}s"
    if sec < 3600:
        return f"{sec // 60}m{sec % 60:02d}s"
    return f"{sec // 3600}h{(sec % 3600) // 60:02d}m"


class Progress:
    """A progress bar that reports honestly even when it cannot draw."""

    def __init__(self, label: str, total: int | None = None, log: Path | None = None,
                 width: int = WIDTH):
        self.label, self.total, self.width = label, total, width
        self.log = log if log is not None else LOG
        self.n = 0
        self.t0 = time.time()
        self.last_draw = 0.0
        self.last_note = ""
        self.done = False
        self.failed: str | None = None
        self.tty = _tty()
        self.extra: dict = {}

    # -- drawing
    def _render(self, note: str) -> str:
        el = time.time() - self.t0
        if self.total:
            frac = min(1.0, self.n / self.total)
            eta = (el / self.n * (self.total - self.n)) if self.n else 0.0
            bar = "#" * int(self.width * frac)
            bar = bar.ljust(self.width)
            head = f"[{bar}] {frac * 100:5.1f}%  {self.n}/{self.total}"
        else:
            bar = " " * self.width
            head = f"[{'spinner'}]   ?  {self.n} items"
            eta = 0.0
        return f"{head}  {self.label}" + (f" - {note}" if note else "") + \
            f"  {_fmt(el)} elapsed" + (f", ETA {_fmt(eta)}" if self.total and self.n else "")

    def _draw(self, note: str, force: bool = False) -> None:
        self.last_note = note
        now = time.time()
        if self.tty:
            if now - self.last_draw < 0.1 and not force:
                return
            sys.stdout.write("\r\033[2K" + self._render(note)[:200])
            sys.stdout.flush()
            self.last_draw = now
        elif force or (self.total and self.n and self.n % max(1, self.total // 10) == 0):
            # Not a terminal: a line every 10% is enough to show it is alive, and it lands in a log.
            print(self._render(note)[:200], flush=True)

    # -- the interface a job uses
    def tick(self, note: str = "", n: int = 1) -> None:
        """Advance by n and redraw. Cheap enough to call every iteration."""
        self.n += n
        self._draw(note)

    def set(self, note: str) -> None:
        """Redraw without advancing - for a stage that is one long step."""
        self._draw(note)

    def note(self, **kw) -> None:
        """Attach fields to the JSON record: model, engine, photos folder, whatever matters."""
        self.extra.update(kw)

    def fail(self, why: str) -> None:
        self.failed = why

    def finish(self) -> None:
        if self.done:
            return
        self.done = True
        el = time.time() - self.t0
        self.n = self.n if self.total is None else self.total
        if self.tty:
            sys.stdout.write("\r\033[2K")
        rate = (self.n / el) if el > 0 and self.n else 0.0
        tail = f"{rate:.1f}/s" if rate else "-"
        if self.failed:
            print(f"FAILED  {self.label}  after {_fmt(el)}  ({self.n} items, {tail})  {self.failed}",
                  flush=True)
        else:
            eta = "" if not self.total or not self.n else f", {_fmt(el / self.n * (self.total - self.n))} left over"
            print(f"DONE    {self.label}  {self.n} items in {_fmt(el)} ({tail}){eta}", flush=True)
        try:
            self.log.parent.mkdir(parents=True, exist_ok=True)
            with self.log.open("a", encoding="utf-8") as f:
                f.write(json.dumps({
                    "label": self.label, "items": self.n, "total": self.total,
                    "seconds": round(el, 2), "items_per_second": round(rate, 3),
                    "finished": not self.failed, "error": self.failed,
                    "finished_at": time.strftime("%Y-%m-%d %H:%M:%S"), **self.extra}) + "\n")
        except Exception as e:
            print(f"  (could not write the progress record: {e})", flush=True)

    # -- context manager
    def __enter__(self) -> "Progress":
        self._draw("starting", force=True)
        return self

    def __exit__(self, exc_type, exc, tb) -> bool:
        if exc is not None and self.failed is None:
            self.failed = f"{exc_type.__name__}: {exc}"
        self.finish()
        return False   # never swallow the error


@contextmanager
def progress(label: str, total: int | None = None, log: Path | None = None,
             **extra) -> Iterator[Progress]:
    with Progress(label, total, log) as p:
        p.note(**extra)
        yield p


def show_history(n: int = 20) -> None:
    """What has run, how long it took, whether it finished."""
    if not LOG.is_file():
        print(f"no runs recorded yet at {LOG}")
        return
    rows = [json.loads(l) for l in LOG.read_text(encoding="utf-8").splitlines() if l.strip()]
    print(f"{len(rows)} runs in {LOG}\n")
    print(f"{'finished_at':<20}{'items':>7}{'seconds':>10}  {'label':<44}ok")
    for r in rows[-n:]:
        print(f"{r.get('finished_at',''):<20}{r.get('items',0):>7}{r.get('seconds',0):>10.1f}  "
              f"{r.get('label','')[:44]:<44}{'y' if r.get('finished') else 'NO'}"
              + (f"  {r.get('error','')}" if r.get("error") else ""))
    bad = [r for r in rows if not r.get("finished")]
    if bad:
        print(f"\n{len(bad)} of {len(rows)} runs did not finish:")
        for r in bad[-5:]:
            print(f"  {r.get('finished_at')} {r.get('label')}: {r.get('error')}")


if __name__ == "__main__":
    if "--history" in sys.argv:
        show_history(int(sys.argv[sys.argv.index("--history") + 1])
                     if len(sys.argv) > sys.argv.index("--history") + 1 else 20)
    else:
        # A self-test, so the thing that reports progress can be shown to work.
        with progress("self-test", total=20) as bar:
            for i in range(20):
                time.sleep(0.05)
                bar.tick(f"step {i + 1}")
        with progress("a failing job", total=3) as bar:
            bar.tick("one")
            raise RuntimeError("demonstrating the failure path")
        show_history(3)
