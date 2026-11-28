@echo off
rem Double-click to retrain the model (about 10-15 minutes).
rem Only needed when the class list changes or you want a fresh model.
title CNN Visualizer - Train Model
cd /d "%~dp0"
set PYTHONUTF8=1

where python >nul 2>nul
if errorlevel 1 (
  echo Python was not found. Make sure Python is installed and on the PATH.
  pause
  exit /b 1
)

python train.py
echo.
echo Done. You can now double-click "Run CNN Visualizer.bat".
pause
