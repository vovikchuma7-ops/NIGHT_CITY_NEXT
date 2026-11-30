@echo off
setlocal
if not exist venv\Scripts\activate.bat (
  echo [ERROR] Run setup.bat first.
  pause
  exit /b 1
)
call venv\Scripts\activate.bat
echo Installing lightweight optional voice, vision, browser and telemetry dependencies.
echo Large image/3D packages are deliberately excluded to protect disk and RAM.
python -m pip install -r requirements-optional.txt
if errorlevel 1 (
  echo [ERROR] Optional dependency installation failed.
  pause
  exit /b 1
)
python -m playwright install chromium
if errorlevel 1 (
  echo [WARNING] Chromium installation failed. Browser automation will be unavailable.
)
echo.
echo Lightweight optional integrations installed.
echo Voice model weights are separate and are downloaded only when configured.
pause
