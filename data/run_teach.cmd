@echo off
cd /d D:\Videos\model
set PYTHONUNBUFFERED=1
rem Answers are terminated with "\n\n", the turn separator that combined_conv.txt
rem actually contains. The tokenizer has no <eos> token - encode('<eos>') gives four
rem ordinary character tokens and decode([2]) is empty - so teaching the special id
rem could never be learned, which is why replies ran on looping on 'o'.
rem The template has spaces and braces, so it must be quoted inside a .cmd rather
rem than passed through a PowerShell -ArgumentList array.
del data\teach_progress.json 2>nul
"venv\Scripts\python.exe" scripts\teach_domain.py ^
  --skill data\skills\country_capital.json ^
  --epochs 120 ^
  --answer-template "The capital of {subject} is {a}." ^
  --progress-json data\teach_progress.json ^
  --save checkpoints\medium186_capitals.pt > data\teach3_log.txt 2> data\teach3_err.txt
echo EXITCODE=%ERRORLEVEL% >> data\teach3_log.txt