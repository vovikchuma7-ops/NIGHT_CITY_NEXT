@echo off
setlocal
cd /d "%~dp0"

where tesseract >nul 2>nul
if not errorlevel 1 (
  echo [OK] Tesseract OCR is already available on PATH.
  pause
  exit /b 0
)

where winget >nul 2>nul
if errorlevel 1 (
  echo [ERROR] winget is unavailable.
  echo Install Tesseract OCR from:
  echo https://github.com/UB-Mannheim/tesseract/wiki
  pause
  exit /b 1
)

echo This installs the Tesseract OCR executable for local screenshot/image text extraction.
echo The Python wrapper is installed separately by install-optional.bat.
choice /C YN /M "Install Tesseract OCR using winget"
if errorlevel 2 exit /b 0

winget install --id UB-Mannheim.TesseractOCR --exact --accept-package-agreements --accept-source-agreements
if errorlevel 1 (
  echo [ERROR] Tesseract installation failed. Use the official download page above.
  pause
  exit /b 1
)

echo.
echo [OK] Tesseract installation requested.
echo Restart NIGHT CITY so the vision plugin can detect the OCR executable.
pause
