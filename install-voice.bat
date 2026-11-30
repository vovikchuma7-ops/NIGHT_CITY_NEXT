@echo off
setlocal EnableExtensions
cd /d "%~dp0"

if not exist "venv\Scripts\python.exe" (
  echo [ERROR] Run setup.bat first.
  pause
  exit /b 1
)

echo ============================================================
echo NIGHT CITY - LOCAL VOICE INSTALLER
echo ============================================================
echo.
echo This installs:
echo   - faster-whisper for local speech recognition
echo   - Piper TTS for local Russian female voice Irina
echo   - the Irina ONNX voice model (about 63 MB)
echo.
echo Whisper model weights are downloaded on first microphone use.
echo Browser microphone capture is used; PyAudio is not required.
echo.
choice /C YN /M "Install local Whisper + Piper Irina"
if errorlevel 2 exit /b 0

echo.
echo [1/4] Installing local speech engines...
"venv\Scripts\python.exe" -m pip install "faster-whisper>=1.0.0" "piper-tts>=1.4.2"
if errorlevel 1 (
  echo [ERROR] Voice package installation failed.
  pause
  exit /b 1
)

if not exist "data\voices" mkdir "data\voices"

echo.
echo [2/4] Downloading Russian Irina ONNX voice...
curl.exe -L --fail --retry 3 -o "data\voices\ru_RU-irina-medium.onnx" "https://huggingface.co/rhasspy/piper-voices/resolve/main/ru/ru_RU/irina/medium/ru_RU-irina-medium.onnx"
if errorlevel 1 (
  echo [ERROR] Voice model download failed.
  pause
  exit /b 1
)

echo.
echo [3/4] Verifying voice model checksum...
powershell -NoProfile -Command "$h=(Get-FileHash -Algorithm SHA256 'data\voices\ru_RU-irina-medium.onnx').Hash.ToLower(); if($h -ne '8ff38212d23da300bbe3705c645e6e5b9475f0bfde01558eb17813e22acaaaaa'){Write-Error 'Voice model checksum mismatch'; exit 1}"
if errorlevel 1 (
  del /q "data\voices\ru_RU-irina-medium.onnx" 2>nul
  echo [ERROR] Voice model checksum mismatch.
  pause
  exit /b 1
)

echo.
echo [4/4] Downloading voice configuration...
curl.exe -L --fail --retry 3 -o "data\voices\ru_RU-irina-medium.onnx.json" "https://huggingface.co/rhasspy/piper-voices/resolve/main/ru/ru_RU/irina/medium/ru_RU-irina-medium.onnx.json"
if errorlevel 1 (
  echo [ERROR] Voice configuration download failed.
  pause
  exit /b 1
)

(
  echo Source: https://huggingface.co/rhasspy/piper-voices/tree/main/ru/ru_RU/irina/medium
  echo Model SHA-256: 8ff38212d23da300bbe3705c645e6e5b9475f0bfde01558eb17813e22acaaaaa
  echo Upstream MODEL_CARD states the training dataset licence is UNKNOWN.
  echo Review the source model card before redistribution or commercial use.
) > "data\voices\NOTICE-irina.txt"

echo.
echo [OK] Local Whisper STT and Piper Irina TTS installed.
echo Restart NIGHT CITY before testing voice.
echo The first Whisper request downloads its model weights and may take time.
echo.
pause
endlocal
exit /b 0
