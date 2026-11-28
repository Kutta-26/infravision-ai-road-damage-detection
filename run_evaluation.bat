@echo off
echo ============================================================
echo InfraVision AI - Running Test Benchmark Evaluation
echo ============================================================
call "%~dp0.venv\Scripts\activate.bat"
python "%~dp0complete_pipeline.py"
pause
