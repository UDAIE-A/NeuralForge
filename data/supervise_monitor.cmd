@echo off
REM Keep the monitor alive. Same failure mode as the trainer: a process started from
REM the harness dies when the harness restarts. Guarded + driven by a repeating
REM trigger so the scheduler, not this script, is what restores it.
cd /d D:\Videos\model

powershell -NoProfile -Command "if (Test-NetConnection -ComputerName 127.0.0.1 -Port 8899 -InformationLevel Quiet -WarningAction SilentlyContinue) { exit 0 } else { exit 1 }"
if %ERRORLEVEL%==0 exit /b 0

echo [%DATE% %TIME%] starting monitor >> data\monitor_supervisor.log.txt
start "" /b "venv\Scripts\python.exe" scripts\monitor_server.py --port 8899 >> data\monitor_log.txt 2>&1
exit /b 0