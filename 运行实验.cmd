@echo off
chcp 65001 >nul
cd /d "%~dp0"
python code\train_and_eval.py
python code\build_report.py
python code\verify.py
pause
