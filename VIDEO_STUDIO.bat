@echo off
setlocal
cd /d "%~dp0" || exit /b 1
if not exist "venv\Scripts\python.exe" (
  echo Run INSTALL_NIGHT_CITY.bat first.
  pause
  exit /b 1
)
"venv\Scripts\python.exe" video_studio.py
if errorlevel 1 pause
