@echo off
setlocal
if not exist venv\Scripts\activate.bat (
  echo [ERROR] Run setup.bat first.
  pause
  exit /b 1
)
echo This installs online/cloud TTS providers.
echo Edge TTS sends text to Microsoft's online service.
echo NVIDIA Riva requires an API key and a network connection.
choice /C YN /M "Continue installing online/cloud TTS providers"
if errorlevel 2 exit /b 0
call venv\Scripts\activate.bat
python -m pip install -r requirements-cloud-tts.txt
if errorlevel 1 (
  echo [ERROR] Cloud TTS dependencies could not be installed.
  pause
  exit /b 1
)
echo Online/cloud TTS providers installed. Local Piper remains the preferred provider.
pause
