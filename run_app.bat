@echo off
echo ============================================================
echo InfraVision AI - Launching Gradio Web Application
echo ============================================================
cd /d "%~dp0"
call "%~dp0.venv\Scripts\activate.bat"
python "%~dp0launch_app.py"
pause
