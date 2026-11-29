@echo off
setlocal
if not exist venv\Scripts\activate.bat (
  echo [ERROR] Run setup.bat first.
  pause
  exit /b 1
)
call venv\Scripts\activate.bat
echo This installs optional voice, vision and browser dependencies.
echo Heavy image/3D generation dependencies are intentionally excluded.
pip install -r requirements-optional.txt
if errorlevel 1 (
  echo [ERROR] Optional dependency installation failed.
  pause
  exit /b 1
)
python -m playwright install chromium
echo Optional integrations installed.
pause
