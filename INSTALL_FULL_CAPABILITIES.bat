@echo off
setlocal EnableExtensions
cd /d "%~dp0"

echo ============================================================
echo NIGHT CITY - FULL OPTIONAL CAPABILITIES INSTALLER
echo ============================================================
echo.
echo This one-step launcher prepares optional integrations:
echo   - Piper Irina + Whisper voice agent dependencies
echo   - browser automation (Playwright Chromium)
echo   - screenshots, webcam and OCR Python dependencies
echo   - Tesseract OCR executable (if winget is available)
echo   - optional Qwen3-VL 4B model for image understanding
echo.
echo The Qwen3-VL download is about 3.3 GB. Your current model
echo will change ONLY if you explicitly approve that prompt.
echo Camera capture will require confirmation in NIGHT CITY.
echo.
if not exist "venv\Scripts\python.exe" (
  echo [ERROR] Project virtual environment not found.
  echo Run INSTALL_NIGHT_CITY.bat first.
  pause
  exit /b 1
)

echo.
echo [1/3] Installing optional Python integrations...
call install-optional.bat
if errorlevel 1 (
  echo [WARNING] Some optional Python dependencies failed.
  echo Review the installer output before continuing.
)

echo.
echo [2/3] Checking Tesseract OCR...
where tesseract >nul 2>nul
if errorlevel 1 (
  where winget >nul 2>nul
  if errorlevel 1 (
    echo [SKIP] winget is unavailable. Install Tesseract manually:
    echo https://github.com/UB-Mannheim/tesseract/wiki
  ) else (
    call install-tesseract.bat
    if errorlevel 1 echo [WARNING] Tesseract was not installed. OCR will remain unavailable.
  )
) else (
  echo [OK] Tesseract is already available.
)

echo.
echo [3/3] Optional multimodal model...
where ollama >nul 2>nul
if errorlevel 1 (
  echo [SKIP] Ollama is not on PATH. Qwen3-VL was not installed.
) else (
  call install-qwen3-vl.bat
  if errorlevel 1 (
    echo [WARNING] Qwen3-VL was not installed or Ollama needs updating.
    echo The existing qwen3:4b configuration was not changed by this launcher.
  )
)

echo.
echo ============================================================
echo INSTALLER FINISHED
echo ============================================================
echo Restart NIGHT CITY before checking /api/agents.
echo Browser voice uses the local /api/stt and /api/tts routes.
echo Backend voice tools additionally need the optional microphone
echo dependencies installed above. Image Q&A needs Qwen3-VL approval.
echo.
pause
endlocal
exit /b 0
