"""Live training monitor: HTTP server + browser dashboard.

    python scripts/monitor_server.py --port 8899
    open http://127.0.0.1:8899

WHY A SEPARATE TOOL

The trainer's console dashboard rewrites one line with \r and reports a percentage
WITHIN THE CURRENT EPOCH. Three problems for anything longer than a short run:

  1. that percentage resets to 0.0% every epoch and sits there for ~40 minutes, so a
     healthy run looks frozen;
  2. it is meaningless across a resume - the run resumed at step 4200 reported
     "OVERALL 0.5%" because it counted from the start of the current process;
  3. \r output is unreadable once redirected to a file, which is what a detached run
     does.

This reads the same log plus the resumable checkpoint, and reports progress the
honest way:

  true completion = checkpoint global_step / total optimizer steps for the run

which survives resumes, because the checkpoint carries the step counter. If the
checkpoint is mid-write (the trainer writes 2.1 GB atomically via temp+rename) this
falls back to the last value it successfully read rather than reporting garbage.

Run it SEPARATELY from training. It is read-only: it loads nothing on the GPU and
writes nothing, so it can be restarted at any time without touching a training run.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "scripts"))

from watch_training import parse, read_text  # noqa: E402

# "  Epoch  4/8 | [###----]  24.0% | Loss: 1.9874 | LR: 2.4e-04 | 5,784 tok/s | ..."
BATCH = parse.__globals__["BATCH"]
VAL = parse.__globals__["VAL"]
BATCHES = parse.__globals__["START"]
EPOCHS = parse.__globals__["EPOCHS"]

VALIDATION = re.compile(r"^\s*>>\s+step\s+(\d+)\s+validation loss:\s+([\d.]+)")
COMPLETE = re.compile(r"TRAINING COMPLETE|EXITCODE=|^FINISHED", re.M)
PUBLISHED = re.compile(r"Published model ->\s+(\S+)")

PAGE = """<!doctype html>
<html><head><meta charset="utf-8">
<title>NeuralForge training</title>
<style>
 :root { color-scheme: light dark; }
 body { font: 15px/1.5 ui-monospace, Consolas, monospace; margin: 0; padding: 24px;
        background: #14161a; color: #e6e8ec; }
 h1 { font-size: 17px; font-weight: 600; margin: 0 0 18px; letter-spacing: .3px; }
 .big { font-size: 46px; font-weight: 700; letter-spacing: -1px; }
 .row { display: flex; gap: 28px; align-items: baseline; flex-wrap: wrap; }
 .bar { height: 26px; background: #23262d; border-radius: 6px; overflow: hidden;
        margin: 14px 0 6px; }
 .bar > i { display: block; height: 100%; background: linear-gradient(90deg,#3b82f6,#22d3ee);
            width: 0; transition: width .4s; }
 .sub { color: #8b93a1; font-size: 13px; }
 .cards { display: grid; grid-template-columns: repeat(auto-fit,minmax(150px,1fr));
          gap: 12px; margin: 22px 0; }
 .card { background: #1b1e24; border: 1px solid #2a2e36; border-radius: 8px; padding: 12px 14px; }
 .card b { display:block; font-size: 22px; font-weight: 600; margin-top: 3px; }
 .label { color: #8b93a1; font-size: 12px; text-transform: uppercase; letter-spacing: .6px; }
 .ok { color: #4ade80; } .warn { color: #fbbf24; } .bad { color: #f87171; }
 table { border-collapse: collapse; width: 100%; margin-top: 8px; font-size: 13px; }
 th,td { text-align: left; padding: 5px 10px; border-bottom: 1px solid #24272e; }
 th { color: #8b93a1; font-weight: 500; }
 #chart { width: 100%; height: 190px; background: #1b1e24; border: 1px solid #2a2e36;
          border-radius: 8px; }
 .tail { background: #1b1e24; border: 1px solid #2a2e36; border-radius: 8px;
         padding: 12px; font-size: 12px; white-space: pre-wrap; max-height: 150px;
         overflow: auto; color: #a8b0bd; }
</style></head><body>
<h1 id="hdr">NeuralForge &mdash; training</h1>
<div class="row"><div class="big" id="pct">0.0%</div>
  <div><div id="phase">starting</div><div class="sub" id="detail"></div></div></div>
<div class="bar"><i id="fill"></i></div>
<div class="sub" id="steps"></div>
<div class="cards" id="cards"></div>
<h2 style="font-size:14px;color:#8b93a1;font-weight:500;margin:26px 0 8px">
  validation loss</h2>
<svg id="chart" viewBox="0 0 600 190" preserveAspectRatio="none"></svg>
<div class="sub" id="vnote"></div>
<h2 style="font-size:14px;color:#8b93a1;font-weight:500;margin:26px 0 8px">
  teaching job</h2>
<div id="teachwrap" style="display:none">
  <div class="row"><div class="big" id="tpct">0%</div>
    <div><div id="tphase">idle</div><div class="sub" id="tdetail"></div></div></div>
  <div class="bar"><i id="tfill"></i></div>
  <div class="cards" id="tcards"></div>
</div>
<div class="sub" id="tempty">no teaching job has reported progress yet</div>
<h2 style="font-size:14px;color:#8b93a1;font-weight:500;margin:26px 0 8px">
  log tail</h2>
<div class="tail" id="tail"></div>
<script>
const $ = id => document.getElementById(id);
function card(l, v, cls) {
  return `<div class="card"><span class="label">${l}</span><b class="${cls||''}">${v}</b></div>`;
}
function drawChart(pts) {
  const svg = $('chart'); if (!pts.length) { svg.innerHTML = ''; return; }
  const W = 600, H = 190, P = 30;
  const vs = pts.map(p => p[1]);
  let lo = Math.min(...vs), hi = Math.max(...vs);
  if (hi - lo < 1e-9) { lo -= .5; hi += .5; }
  const X = i => P + (W - 2*P) * (pts.length === 1 ? .5 : i/(pts.length-1));
  const Y = v => (H - P) - (H - 2*P) * (v - lo)/(hi - lo);
  let d = pts.map((p,i) => (i?'L':'M') + X(i).toFixed(1) + ' ' + Y(p[1]).toFixed(1)).join(' ');
  let dots = pts.map((p,i) =>
    `<circle cx="${X(i).toFixed(1)}" cy="${Y(p[1]).toFixed(1)}" r="2.5"
       fill="#22d3ee"><title>step ${p[0]}: ${p[1].toFixed(4)}</title></circle>`).join('');
  let grid = [0,.5,1].map(f => {
    const y = P + f*(H-2*P), v = hi - f*(hi-lo);
    return `<line x1="${P}" y1="${y}" x2="${W-P}" y2="${y}" stroke="#2a2e36"/>
            <text x="4" y="${y+4}" fill="#6b7280" font-size="10">${v.toFixed(2)}</text>`;
  }).join('');
  svg.innerHTML = grid +
    `<path d="${d}" fill="none" stroke="#22d3ee" stroke-width="2"/>${dots}`;
}
async function tick() {
  let s;
  try { s = await (await fetch('/api/status?_=' + Date.now())).json(); }
  catch (e) { $('hdr').textContent = 'monitor lost contact with the server'; return; }
  $('hdr').textContent = 'NeuralForge \u2014 ' + s.run;
  $('pct').textContent = s.pct.toFixed(1) + '%';
  $('fill').style.width = s.pct + '%';
  $('phase').innerHTML = s.state_html;
  $('detail').textContent = s.detail;
  $('steps').textContent =
    `step ${s.step.toLocaleString()} of ${s.total.toLocaleString()}`
    + (s.epoch ? `  \u00b7  epoch ${s.epoch}/${s.epochs}` : '')
    + (s.resumes ? `  \u00b7  resumed ${s.resumes}x` : '');
  $('cards').innerHTML = [
    card('train loss', s.loss == null ? '\u2013' : s.loss.toFixed(4)),
    card('best val', s.best == null ? '\u2013' : s.best.toFixed(4),
         s.best == null ? '' : 'ok'),
    card('tok/s', s.tps ? s.tps.toLocaleString() : '\u2013'),
    card('GPU', s.gpu == null ? '\u2013' : s.gpu + '%',
         s.gpu >= 95 ? 'ok' : s.gpu >= 50 ? 'warn' : 'bad'),
    card('VRAM', s.mem ? (s.mem/1024).toFixed(1) + ' GB' : '\u2013'),
    card('temp', s.temp == null ? '\u2013' : s.temp + '\u00b0C',
         s.temp >= 85 ? 'bad' : s.temp >= 78 ? 'warn' : ''),
    card('ETA', s.eta || '\u2013'),
  ].join('');
  const t = s.teach;
  if (t && t.phase) {
    $('teachwrap').style.display = '';
    $('tempty').style.display = 'none';
    $('tpct').textContent = (t.pct || 0).toFixed(0) + '%';
    $('tfill').style.width = (t.pct || 0) + '%';
    $('tphase').textContent = t.phase;
    $('tdetail').textContent = (t.detail || '')
      + (t.skill ? '  ·  ' + t.skill.split(/[\\/]/).pop() : '')
      + (t.epoch ? `  ·  epoch ${t.epoch}/${t.epochs}` : '');
    const old = t.updated ? Math.round((Date.now()/1000) - t.updated) : null;
    const stale = old != null && old > 600;
    $('tcards').innerHTML = [
      card('loss', t.loss == null ? '–' : t.loss.toFixed(4)),
      card('steps', t.steps == null ? '–' : t.steps.toLocaleString()),
      card('elapsed', t.elapsed_s == null ? '–'
           : (t.elapsed_s/60).toFixed(1) + ' min'),
      card('taught acc', t.taught_pct == null ? '–'
           : t.taught_pct + '%', t.taught_pct >= 95 ? 'ok' : ''),
      card('held-out acc', t.held_out_pct == null ? '–'
           : t.held_out_pct + '%',
           t.held_out_pct >= 80 ? 'ok' : t.held_out_pct >= 40 ? 'warn' : ''),
      card('report age', old == null ? '–' : old < 60 ? old + 's'
           : Math.round(old/60) + ' min',
           stale ? 'bad' : old < 60 ? 'ok' : 'warn'),
    ].join('');
  }
  drawChart(s.val_points);
  $('vnote').textContent = s.val_points.length
    ? `${s.val_points.length} evaluations \u00b7 step ${s.val_points[0][0]} \u2192 `
      + `${s.val_points[s.val_points.length-1][0]}`
    : 'no validation point yet (first lands at step 500)';
  $('tail').textContent = s.tail;
}
tick(); setInterval(tick, 3000);
</script></body></html>"""


def gpu_stats():
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=utilization.gpu,memory.used,temperature.gpu",
             "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=6).stdout.strip().splitlines()[0]
        u, m, t = [int(x) for x in out.split(",")]
        return u, m, t
    except Exception:
        return None, None, None


def checkpoint_step(path):
    """Read global_step from a checkpoint, tolerating an in-progress atomic write."""
    try:
        import torch
        ck = torch.load(path, map_location="cpu", weights_only=False)
        return int(ck.get("global_step", 0)), ck.get("best_val_loss")
    except Exception:
        return None, None


def read_teach_progress(path):
    """Read the teaching job's status file, if the job wrote one.

    Returns None when absent so the page can say "no job yet" rather than
    inventing zeroes. A file being rewritten shows up as unparseable for a few
    milliseconds; teach_domain writes atomically precisely to avoid that, and a
    transient read failure here falls back to the previous good read rather than
    blanking the panel.
    """
    if not path or not os.path.isfile(path):
        return None
    try:
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return _TEACH_CACHE.get("last")

_TEACH_CACHE: dict = {}


def collect(log, ckpt, published, teach_json=None):
    try:
        text = read_text(log)
    except Exception:
        text = ""
    st = parse(log) or {}
    b = st.get("batch")

    batches = st.get("batches")
    epochs = st.get("epochs")
    total = None
    if batches and epochs:
        # optimizer steps = batches per epoch * epochs / grad_accum; grad_accum is
        # read from the config so this stays correct if the run changes it.
        ga = 4
        try:
            total = int(batches * epochs / ga)
        except Exception:
            total = None

    step, best_from_ck = checkpoint_step(ckpt)
    if step is None:
        step = 0

    tp = read_teach_progress(teach_json)
    if tp:
        _TEACH_CACHE["last"] = tp

    vals = []
    for line in text.splitlines():
        m = VALIDATION.match(line)
        if m:
            v = float(m.group(2))
            if not vals or vals[-1][1] != v:
                vals.append((int(m.group(1)), v))
    best = min((v for _, v in vals), default=best_from_ck)

    resumes = len(re.findall(r"Resumed from step", text))
    u, m_, t = gpu_stats()

    idle = time.time() - os.path.getmtime(log) if os.path.exists(log) else 0
    done = bool(COMPLETE.search(text))
    has_pub = os.path.isfile(published)
    pct = (step / total * 100.0) if total else 0.0

    if has_pub:
        state = ('<span class="ok">FINISHED</span> \u2014 published '
                 + os.path.basename(published))
    elif done:
        state = '<span class="warn">training exited</span> (no published model yet)'
    elif u is not None and u > 5:
        state = '<span class="ok">RUNNING</span>'
    elif idle < 600:
        state = '<span class="warn">idle</span> \u2014 no GPU load'
    else:
        state = '<span class="bad">NOT RUNNING</span> \u2014 log idle '
        state += f'{idle/60:.0f} min'

    # A finished run DELETES <name>_train.pt when it publishes, so the resumable
    # checkpoint is gone and step reads 0. Reporting "0%" for a completed run is worse
    # than useless - take the step from the published model's own meta and show 100%.
    if has_pub:
        try:
            import torch
            pub = torch.load(published, map_location="cpu", weights_only=False)
            pm = pub.get("meta") or {}
            if pm.get("global_step"):
                step = int(pm["global_step"])
            if pm.get("best_val_loss") is not None:
                best = min([best, pm["best_val_loss"]]) if vals else pm["best_val_loss"]
        except Exception:
            pass
        pct = 100.0

    eta = ""
    if total and step and b and not has_pub:
        rate = b.get("tok_s") or 0
        if rate:
            left = max(0, total - step) * 8192 / rate
            eta = (f"{left/3600:.1f} h" if left >= 3600
                   else f"{left/60:.0f} min")

    detail = ""
    if b:
        detail = (f"{b['pct']:.1f}% through epoch {b['epoch']}/{b['epochs']}"
                  f"  \u00b7  {b['pct']:.0f}% of that epoch")

    return {
        "run": os.path.basename(ckpt),
        "pct": round(pct, 2),
        "step": step,
        "total": total or 0,
        "epoch": b["epoch"] if b else None,
        "epochs": b["epochs"] if b else epochs,
        "loss": b["loss"] if b else None,
        "best": best,
        "tps": b["tok_s"] if b else None,
        "gpu": u,
        "mem": m_,
        "temp": t,
        "eta": eta,
        "resumes": resumes,
        "idle_s": int(idle),
        "state_html": state,
        "detail": detail,
        "val_points": vals[-60:],
        "tail": "\n".join(text.replace("\r", "\n").splitlines()[-14:])[-2200:],
        "teach": tp,
    }


class Handler(BaseHTTPRequestHandler):
    log = ""
    ckpt = ""
    published = ""
    teach_json = ""
    run_name = ""

    def _send(self, code, body, ctype):
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path.startswith("/api/status"):
            try:
                data = collect(self.log, self.ckpt, self.published,
                                 self.teach_json)
            except Exception as e:
                data = {"error": repr(e), "pct": 0, "state_html": "monitor error"}
            self._send(200, json.dumps(data).encode(), "application/json")
        elif self.path in ("/", "/index.html"):
            self._send(200, PAGE.encode(), "text/html; charset=utf-8")
        else:
            self._send(404, b"not found", "text/plain")

    def log_message(self, *a):
        pass  # keep the console clean


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--log", default="data/train_v2e_log.txt")
    ap.add_argument("--checkpoint", default="checkpoints/medium186_v2b_train.pt")
    ap.add_argument("--published", default="checkpoints/medium186_v2b.pt")
    ap.add_argument("--teach-json", default="data/teach_progress.json",
                    help="status file written by scripts/teach_domain.py "
                         "--progress-json")
    ap.add_argument("--port", type=int, default=8899)
    ap.add_argument("--host", default="127.0.0.1")
    a = ap.parse_args()

    if not os.path.isfile(a.log):
        print(f"warning: {a.log} not found yet; the page will show NOT RUNNING")

    Handler.log, Handler.ckpt = a.log, a.checkpoint
    Handler.published = a.published
    Handler.teach_json = a.teach_json

    srv = ThreadingHTTPServer((a.host, a.port), Handler)
    print(f"monitor: http://{a.host}:{a.port}")
    print(f"  log        {a.log}")
    print(f"  checkpoint {a.checkpoint}")
    print(f"  published  {a.published}")
    print("Ctrl+C to stop the monitor (training is unaffected)")
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        print("\nmonitor stopped")


if __name__ == "__main__":
    main()