@echo off
setlocal EnableExtensions
cd /d "%~dp0"
title NIGHT CITY - Complete Installer

echo ============================================================
echo                 NIGHT CITY - COMPLETE SETUP
echo ============================================================
echo.
echo This wizard will:
echo   1. Install Python dependencies and build the web interface.
echo   2. Install local Whisper speech recognition and Piper Irina voice.
echo   3. Check Ollama and the qwen3:4b model.
echo   4. Start NIGHT CITY.
echo.
echo Requirements: Python 3.10+, Node.js 18+, Ollama, internet access.
echo The local voice model is about 63 MB. Whisper weights download on first use.
echo.
pause

echo.
echo [1/5] Installing backend and frontend...
call "%~dp0setup.bat"
if errorlevel 1 goto :failed

echo.
echo [2/5] Checking FFmpeg and ffprobe for Video Studio...
where ffmpeg.exe >nul 2>nul
if errorlevel 1 goto :install_ffmpeg
where ffprobe.exe >nul 2>nul
if errorlevel 1 goto :install_ffmpeg
echo FFmpeg and ffprobe are available.
goto :voice

:install_ffmpeg
echo [WARNING] FFmpeg/ffprobe are required for Video Studio but were not found on PATH.
where winget.exe >nul 2>nul
if errorlevel 1 (
  echo Install FFmpeg from https://ffmpeg.org/download.html and add its bin folder to PATH.
  echo Then reopen the terminal and run this installer again.
  goto :failed
)
choice /C YN /M "Install FFmpeg using Windows Package Manager now"
if errorlevel 2 goto :failed
winget install --id Gyan.FFmpeg --exact --source winget --accept-source-agreements --accept-package-agreements
if errorlevel 1 goto :failed
echo FFmpeg installation was requested. Close this window, reopen the terminal,
echo and run INSTALL_NIGHT_CITY.bat again so the updated PATH is loaded.
pause
exit /b 0

:voice
echo.
echo [3/5] Installing local Russian voice...
call "%~dp0install-voice.bat"
if errorlevel 1 goto :failed

echo.
echo [4/5] Checking Ollama...
where ollama.exe >nul 2>nul
if errorlevel 1 (
  echo [ERROR] Ollama is not installed or not on PATH.
  echo Install Ollama from https://ollama.com/download and reopen this installer.
  goto :failed
)

powershell -NoProfile -Command "if (Test-NetConnection 127.0.0.1 -Port 11434 -InformationLevel Quiet) { exit 0 } else { exit 1 }" >nul 2>nul
if errorlevel 1 (
  echo Starting Ollama service...
  start "NIGHT CITY - Ollama" /min cmd /c ollama serve
  timeout /t 8 /nobreak >nul
)

ollama list 2>nul | findstr /i /c:"qwen3:4b" >nul
if errorlevel 1 (
  echo The required chat model qwen3:4b is not installed.
  choice /C YN /M "Download qwen3:4b now (about 2.5 GB)"
  if errorlevel 2 (
    echo [WARNING] Model download skipped. Chat requests will fail until it is installed.
    goto :launch
  )
  ollama pull qwen3:4b
  if errorlevel 1 goto :failed
)

:launch
echo.
echo [5/5] Starting NIGHT CITY...
call "%~dp0START_NIGHT_CITY.bat"
exit /b %ERRORLEVEL%

:failed
echo.
echo ============================================================
echo [ERROR] Installation did not complete.
echo Read the error above, correct it, then run this installer again.
echo The existing project files and local data were not deleted.
echo ============================================================
pause
exit /b 1
