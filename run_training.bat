@echo off
echo ============================================================
echo InfraVision AI - Running Full Model Training Pipeline
echo ============================================================
call "%~dp0.venv\Scripts\activate.bat"
python -u "%~dp0run_experiments.py"
pause
