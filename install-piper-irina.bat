@echo off
setlocal EnableExtensions
cd /d "%~dp0"

if not exist "venv\Scripts\python.exe" (
  echo [ERROR] Run setup.bat first.
  pause
  exit /b 1
)

echo ============================================================
echo NIGHT CITY - optional local Piper voice: Irina (Russian)
echo ============================================================
echo.
echo This installs the Piper TTS engine and downloads the Russian
echo Irina medium ONNX voice model (about 63 MB) into data\voices.
echo.
echo IMPORTANT LICENCE NOTE:
echo The upstream repository is marked MIT, but this individual
echo model card says the training dataset licence is UNKNOWN.
echo This script does not redistribute the model. Review the
echo upstream model card and use it only if you accept that status.
echo.
choice /C YN /M "Continue with this optional local voice installation"
if errorlevel 2 exit /b 0

if not exist "data\voices" mkdir "data\voices"

echo.
echo [1/4] Installing Piper TTS into the project virtual environment...
"venv\Scripts\python.exe" -m pip install "piper-tts>=1.4.2"
if errorlevel 1 (
  echo [ERROR] Piper installation failed.
  pause
  exit /b 1
)

echo.
echo [2/4] Downloading Russian Irina voice model...
curl.exe -L --fail --retry 3 -o "data\voices\ru_RU-irina-medium.onnx" "https://huggingface.co/rhasspy/piper-voices/resolve/main/ru/ru_RU/irina/medium/ru_RU-irina-medium.onnx"
if errorlevel 1 (
  echo [ERROR] Voice model download failed.
  pause
  exit /b 1
)

echo.
echo [3/4] Verifying model checksum...
powershell -NoProfile -Command "$h=(Get-FileHash -Algorithm SHA256 'data\voices\ru_RU-irina-medium.onnx').Hash.ToLower(); if($h -ne '8ff38212d23da300bbe3705c645e6e5b9475f0bfde01558eb17813e22acaaaaa'){Write-Error 'Voice model checksum mismatch'; exit 1}"
if errorlevel 1 (
  del /q "data\voices\ru_RU-irina-medium.onnx" 2>nul
  echo [ERROR] The downloaded voice model did not match the published checksum.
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
echo [OK] Piper engine and Irina model installed locally.
echo Restart NIGHT CITY to clear any previous Piper initialization failure.
echo The configured model path already points to this file.
echo.
pause
