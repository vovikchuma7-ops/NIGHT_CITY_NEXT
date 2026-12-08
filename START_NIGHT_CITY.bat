@echo off
setlocal EnableExtensions
chcp 65001 >nul
title NIGHT CITY 1.0 Launcher

set "ROOT=%~dp0"
set "BACKEND_PORT=7341"
set "OLLAMA_PORT=11434"
set "URL=http://127.0.0.1:7341"

cd /d "%ROOT%" || goto :error

echo ============================================================
echo                 NIGHT CITY 1.0
echo ============================================================
echo.

if not exist "%ROOT%venv\Scripts\python.exe" (
    echo [ERROR] Python environment not found.
    goto :error
)
set "PYTHON=%ROOT%venv\Scripts\python.exe"

if not exist "%ROOT%jarvis\main.py" (
    echo [ERROR] Backend source not found.
    goto :error
)

echo [0/4] Building frontend from current source...
where npm.cmd >nul 2>nul
if errorlevel 1 (
    echo [ERROR] npm.cmd was not found. Install Node.js LTS, then run this launcher again.
    goto :error
)
pushd "%ROOT%web"
call npm.cmd run build
if errorlevel 1 (
    popd
    echo [ERROR] Frontend build failed. NIGHT CITY was not started.
    goto :error
)
popd
if not exist "%ROOT%web\dist\index.html" (
    echo [ERROR] Frontend build did not produce web\dist\index.html.
    goto :error
)

echo [1/4] Checking Ollama...

powershell -NoProfile -Command "if (Test-NetConnection 127.0.0.1 -Port %OLLAMA_PORT% -InformationLevel Quiet) { exit 0 } else { exit 1 }" >nul 2>nul

if errorlevel 1 (
    where ollama.exe >nul 2>nul
    if not errorlevel 1 (
        echo Starting Ollama...
        start "NIGHT CITY - Ollama" /min cmd /c ollama serve
        timeout /t 5 /nobreak >nul
    )
)

powershell -NoProfile -Command "if (Test-NetConnection 127.0.0.1 -Port %OLLAMA_PORT% -InformationLevel Quiet) { exit 0 } else { exit 1 }" >nul 2>nul

if errorlevel 1 (
    echo [WARNING] Ollama is not responding.
    echo NIGHT CITY will start, but AI requests may fail.
) else (
    echo Ollama is available.
    ollama list 2>nul | findstr /i /c:"qwen3:4b" >nul
    if errorlevel 1 (
        echo [WARNING] qwen3:4b was not found.
    ) else (
        echo Model qwen3:4b is installed.
    )
)

echo.
echo [2/4] Checking NIGHT CITY backend...

powershell -NoProfile -Command "if (Test-NetConnection 127.0.0.1 -Port %BACKEND_PORT% -InformationLevel Quiet) { exit 0 } else { exit 1 }" >nul 2>nul

if errorlevel 1 (
    echo Starting backend...
   start "NIGHT CITY - Backend" /D "%ROOT%" "%PYTHON%" -m jarvis.main --host 127.0.0.1 --port %BACKEND_PORT% --no-browser
) else (
    echo Port is occupied. Checking the NIGHT CITY API...
)

echo.
echo [3/4] Waiting for backend...

powershell -NoProfile -Command "$end=(Get-Date).AddSeconds(60); do { try { $h=Invoke-RestMethod '%URL%/api/health' -TimeoutSec 2; if ($h.status -eq 'online' -and $null -ne $h.agents -and $null -ne $h.permission_mode -and $h.model.provider) { exit 0 } } catch {}; Start-Sleep -Milliseconds 500 } while ((Get-Date) -lt $end); exit 1"

if errorlevel 1 (
    echo [ERROR] Backend did not start within 60 seconds.
    echo Check the NIGHT CITY - Backend window.
    goto :error
)

echo.
echo [4/4] Opening NIGHT CITY...
start "" "%URL%"

echo.
echo ============================================================
echo NIGHT CITY IS RUNNING
echo Address: %URL%
echo Keep the Backend window open.
echo ============================================================
echo.
pause
endlocal
exit /b 0

:error
echo.
echo NIGHT CITY launcher encountered an error.
echo Check the messages above.
echo.
pause
exit /b 1
