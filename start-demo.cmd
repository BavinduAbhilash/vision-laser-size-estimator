@echo off
setlocal
cd /d "%~dp0"
echo Preparing the object measurement demo...
py -m uv sync --extra yolo
if errorlevel 1 exit /b %errorlevel%
echo Starting the local UI at http://127.0.0.1:8765
py -m uv run python scripts\training_dashboard.py --open-browser %*
