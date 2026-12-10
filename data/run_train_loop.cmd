@echo off
REM Self-healing training wrapper.
REM
REM Each STATUS_CONTROL_C_EXIT kill (power event, session reset) ends one attempt.
REM The loop resumes from checkpoints\medium186_v2b_train.pt, which carries model,
REM optimizer and scheduler state, so the only cost of a kill is the steps since the
REM last save (~3.6 min at --save-interval 150).
REM
REM The loop exits when the trainer PUBLISHES checkpoints\medium186_v2b.pt, which it
REM only does on a completed run (including a legitimate early stop). So this
REM terminates by itself and cannot spin forever.
REM
REM Safety valve: if attempts hit the cap without publishing, stop rather than
REM hammer the GPU indefinitely.

cd /d D:\Videos\model
set PYTHONUNBUFFERED=1
set ATTEMPT=0
set MAXATTEMPTS=40

:retry
set /a ATTEMPT+=1
echo ================================================================
echo ATTEMPT %ATTEMPT% of %MAXATTEMPTS%  started %DATE% %TIME%
echo ================================================================

if exist "checkpoints\medium186_v2b.pt" (
  echo Already published - nothing to do.
  goto done
)

REM Resume only when a resumable checkpoint exists. A completed run DELETES
REM <name>_train.pt when it publishes, so "no _train.pt and no published model" means
REM the very first attempt was killed before its first save - start clean in that
REM case rather than passing --resume a missing file.
if exist "checkpoints\medium186_v2b_train.pt" (
  echo Resuming from checkpoints\medium186_v2b_train.pt
  "venv\Scripts\python.exe" train.py ^
    --config configs\retrain_v2.json ^
    --data data\prepared\train.txt ^
    --val-data data\prepared\val.txt ^
    --name medium186_v2b ^
    --resume checkpoints\medium186_v2b_train.pt ^
    --save-interval 150 ^
    >> data\train_v2e_log.txt 2>> data\train_v2e_err.txt
) else (
  echo No resumable checkpoint - starting from scratch.
  "venv\Scripts\python.exe" train.py ^
    --config configs\retrain_v2.json ^
    --data data\prepared\train.txt ^
    --val-data data\prepared\val.txt ^
    --name medium186_v2b ^
    --save-interval 150 ^
    >> data\train_v2e_log.txt 2>> data\train_v2e_err.txt
)

echo ATTEMPT %ATTEMPT% exited with code %ERRORLEVEL% at %TIME%

if exist "checkpoints\medium186_v2b.pt" goto done

if %ATTEMPT% GEQ %MAXATTEMPTS% (
  echo Reached %MAXATTEMPTS% attempts without publishing. Stopping.
  goto done
)

echo No published model yet - resuming from the last checkpoint in a moment.
timeout /t 15 /nobreak >nul
goto retry

:done
echo ================================================================
echo FINISHED  attempts=%ATTEMPT%  %DATE% %TIME%
if exist "checkpoints\medium186_v2b.pt" (
  echo Published: checkpoints\medium186_v2b.pt
) else (
  echo WARNING: no published model. Last attempt log tail:
  powershell -NoProfile -Command "Get-Content data\train_v2e_log.txt -Tail 25"
)
echo ================================================================