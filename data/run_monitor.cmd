@echo off
cd /d D:\Videos\model
set PYTHONUNBUFFERED=1
"venv\Scripts\python.exe" scripts\monitor_server.py --port 8899 > data\monitor_log.txt 2>&1