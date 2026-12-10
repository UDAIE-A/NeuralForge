"""Regression tests for webui/image_api.py - reporting a failed job, not the diffusion.

The bug these exist for: a clothes run that died reported itself as finished. studio_worker.py
ends every job - success or failure - with a timing line, and the page took the LAST log line as
the error message. So an out-of-memory crash after 61s of model loading, and a run that really
did finish, both ended on "finished in Ns": the page showed no images and the words "finished",
which is indistinguishable from success. Nothing here loads a model.

Run: venv\\Scripts\\python.exe scripts\\test_image_api.py
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from webui import image_api as I  # noqa: E402

FAILURES: list[str] = []


def check(name: str, cond: bool, detail: str = "") -> None:
    if cond:
        print(f"ok   {name}")
    else:
        print(f"FAIL {name}  {detail}")
        FAILURES.append(name)


# real log tails, copied out of the worker
CRASH = [
    "device for masks: GPU (8% of its memory in use)",
    "device for generation: GPU (9% of its memory in use)",
    "Traceback (most recent call last):",
    '  File "scripts/studio_worker.py", line 109, in run_job',
    "    change_clothes.main(list(msg.get(\"argv\", [])))",
    "  File \"model_loading_utils.py\", line 196, in load_state_dict",
    "MemoryError",
    "failed after 61.5s",
]
ARGPARSE = [
    "image [prompt]",
    "studio_worker.py: error: argument --parts: invalid choice: 'nonsense' "
    "(choose from upper, lower, full)",
    "failed after 0.0s",
]
NOTHING = [
    "segmented (precise) in 14.6s, clothes found: none",
    "nothing to repaint - clothes found: none. Try --parts full.",
    "failed after 15.1s",
]
CANCELLED = ["stopped - models kept loaded for the next run", "failed after 3.2s"]
OK = ["segmented (precise) in 14.6s", "[1/2] 14.8s  seed=1", "finished in 30.2s"]


# ------------------------------------------------------------------ the line shown on failure

def test_the_reason_is_never_the_timing():
    for name, log, want in (("MemoryError", CRASH, "MemoryError"),
                            ("argparse", ARGPARSE, "invalid choice"),
                            ("nothing to repaint", NOTHING, "nothing to repaint")):
        got = I.reason_from_log(log)
        check(f"{name}: names the failure", want in got, f"got {got!r}")
        check(f"{name}: not the timing", got not in log[-1:], f"got {got!r}")


def test_a_clean_log_yields_nothing():
    check("a successful run reports no error", I.reason_from_log(OK) == "", I.reason_from_log(OK))
    check("an empty log reports no error", I.reason_from_log([]) == "")
    check("a cancelled run reports no error", I.reason_from_log(CANCELLED) == "",
          I.reason_from_log(CANCELLED))


def test_progress_bars_are_never_the_reason():
    bar = ["  75%|#########   | 3/4 [00:09<00:03,  3.04s/it]", "failed after 2.0s"]
    check("a bare bar is not a reason", I.reason_from_log(bar) == "", I.reason_from_log(bar))


# ------------------------------------------------------------------ the job object

def test_a_failed_job_carries_its_reason():
    job = I.Job("clothes", ["x"], None, {})
    job.log.extend(CRASH)
    job.finish(1)
    check("status is error", job.status == "error", job.status)
    check("error is the traceback's last line", "MemoryError" in job.error, repr(job.error))
    check("error is not the timing", "failed after" not in job.error, repr(job.error))
    check("to_dict exposes it", job.to_dict()["error"] == job.error)


def test_a_cancelled_job_is_not_an_error():
    job = I.Job("clothes", ["x"], None, {})
    job.log.extend(CANCELLED)
    job.finish(130)
    check("status is stopped", job.status == "stopped", job.status)
    check("stopped is not an error", job.error == "", repr(job.error))


def test_a_good_job_is_untouched():
    job = I.Job("clothes", ["x"], None, {})
    job.log.extend(OK)
    job.finish(0)
    check("status is done", job.status == "done", job.status)
    check("no error on success", job.error == "", repr(job.error))
    check("returncode is kept", job.to_dict()["returncode"] == 0)


def test_a_stopped_job_is_not_reported_as_failed():
    job = I.Job("clothes", ["x"], None, {})
    job.status = "stopping"
    job.finish(1)
    check("stop wins over error", job.status == "stopped", job.status)


# ------------------------------------------------------------------ the worker's control lines

def test_fail_line_is_parsed():
    """@@FAIL carries the reason; a malformed one must not take the log pump down with it."""
    worker = I.Worker()
    for line, want in (("@@FAIL 1 MemoryError", "MemoryError"),
                       ("@@FAIL 2 the job exited with code 2", "the job exited with code 2"),
                       ("@@FAIL 2", ""),          # argparse case: the log holds the real line
                       ("@@FAIL", "")):
        worker.job = I.WorkerJob(["x"], Path("."), {})
        worker.job.log.extend(CRASH if want == "MemoryError" else ARGPARSE)
        try:
            worker._line(line)
            got = worker.job.error
        except Exception as e:                    # a raise here kills the pump and hangs the job
            check(f"{line!r} parses", False, f"raised {e!r}")
            continue
        check(f"{line!r} parses", got == want, f"got {got!r}")
        worker.job = None


def test_end_line_still_finishes_the_job():
    worker = I.Worker()
    job = I.WorkerJob(["x"], Path("."), {})
    job.log.extend(OK)
    worker.job = job
    worker._line("@@MODELS {}")                   # must not be mistaken for a job line
    check("@@MODELS leaves the job alone", worker.job is job)
    worker._line("@@END abc123 0")
    check("@@END closes the job", worker.job is None)
    check("@@END marks it done", job.status == "done", job.status)


if __name__ == "__main__":
    for fn in (test_the_reason_is_never_the_timing, test_a_clean_log_yields_nothing,
               test_progress_bars_are_never_the_reason, test_a_failed_job_carries_its_reason,
               test_a_cancelled_job_is_not_an_error, test_a_good_job_is_untouched,
               test_a_stopped_job_is_not_reported_as_failed, test_fail_line_is_parsed,
               test_end_line_still_finishes_the_job):
        print(f"--- {fn.__name__}")
        fn()
    print(f"\n{len(FAILURES)} failed")
    sys.exit(1 if FAILURES else 0)