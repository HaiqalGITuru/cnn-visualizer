@echo off
rem Double-click this file to run CNN Visualizer.
rem The server runs in this window, then the big-screen view opens in the browser automatically.
rem To stop: close this window (or press Ctrl+C).
title CNN Visualizer
cd /d "%~dp0"
set PYTHONUTF8=1

where python >nul 2>nul
if errorlevel 1 (
  echo Python was not found. Make sure Python is installed and on the PATH.
  pause
  exit /b 1
)
if not exist model.pt (
  echo model.pt not found. Run "Train Model.bat" first.
  pause
  exit /b 1
)

echo Starting the server... the big-screen view will open in a few seconds.
echo The address for the tablet is shown below ("Tablet (drawing)").
echo.
rem open the big-screen view once the server is ready (wait 12 seconds)
start "" /min cmd /c "timeout /t 12 /nobreak >nul & start "" http://localhost:8001/?mode=view"

python server.py
echo.
echo The server stopped. If there is an error message above, take a screenshot of this window.
pause
