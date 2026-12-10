@echo off
cd /d D:\Videos\model
set PYTHONUNBUFFERED=1
"venv\Scripts\python.exe" train.py --config configs\retrain_v2.json --data data\prepared\train.txt --val-data data\prepared\val.txt --name medium186_v2b --resume checkpoints\medium186_v2b_train.pt --save-interval 150 > data\train_v2d_log.txt 2> data\train_v2d_err.txt
echo EXITCODE=%ERRORLEVEL% >> data\train_v2d_log.txt