@echo off
REM Idempotent supervisor. Scheduled to re-check every few minutes.
REM
REM The previous in-process retry loop could not help, because it was itself a
REM process on the machine: when the machine died, the retry logic died with it and
REM Task Scheduler marked the task complete, leaving 18 hours of nothing.
REM
REM Putting the guard here and driving it from a REPEATING trigger moves the
REM supervision into the scheduler, which outlives any single process. Each trigger
REM asks three questions and only acts on "yes":
REM   1. has the run published its final model?  -> nothing to do, exit quietly
REM   2. is a training process alive?            -> do not interfere, exit
REM   3. is the checkpoint advancing?            -> dead run, resume it
REM
REM Exactly one of those can be true, so repeated triggers are safe.

cd /d D:\Videos\model
set PYTHONUNBUFFERED=1
set PUB=checkpoints\medium186_v2b.pt
set CKPT=checkpoints\medium186_v2b_train.pt
set LOG=data\train_v2f_log.txt

REM 1. finished already
if exist "%PUB%" exit /b 0

REM 2. a trainer is already running (python process holding the checkpoint dir)
powershell -NoProfile -Command ^
  "if (Get-CimInstance Win32_Process -Filter \"Name='python.exe'\" | Where-Object { $_.CommandLine -like '*train.py*' }) { exit 0 } else { exit 1 }"
if %ERRORLEVEL%==0 exit /b 0

REM 3. nothing running and nothing published - resume from the last checkpoint
if exist "%CKPT%" (
  echo [%DATE% %TIME%] supervisor: resuming from %CKPT% >> data\supervisor_log.txt
  "venv\Scripts\python.exe" train.py ^
    --config configs\retrain_v2.json ^
    --data data\prepared\train.txt ^
    --val-data data\prepared\val.txt ^
    --name medium186_v2b ^
    --resume "%CKPT%" ^
    --save-interval 150 >> "%LOG%" 2>> data\train_v2f_err.txt
) else (
  echo [%DATE% %TIME%] supervisor: no checkpoint, starting fresh >> data\supervisor_log.txt
  "venv\Scripts\python.exe" train.py ^
    --config configs\retrain_v2.json ^
    --data data\prepared\train.txt ^
    --val-data data\prepared\val.txt ^
    --name medium186_v2b ^
    --save-interval 150 >> "%LOG%" 2>> data\train_v2f_err.txt
)

echo [%DATE% %TIME%] supervisor: trainer exited with %ERRORLEVEL% >> data\supervisor_log.txt
exit /b 0