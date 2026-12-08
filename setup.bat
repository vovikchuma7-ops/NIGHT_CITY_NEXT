@echo off
setlocal

echo.
echo  ====================================================
echo   NIGHT CITY setup
echo  ====================================================
echo.

where python >nul 2>&1
if errorlevel 1 (
  echo [ERROR] Python is not on PATH. Install Python 3.10+ first.
  pause
  exit /b 1
)

if not exist venv (
  echo [py]  creating virtual environment...
  python -m venv venv
)

call venv\Scripts\activate.bat

echo [py]  upgrading pip...
python -m pip install --upgrade pip --disable-pip-version-check >nul

echo [py]  installing core requirements...
pip install -r requirements.txt
if errorlevel 1 (
  echo [ERROR] pip install failed. Check requirements.txt.
  pause
  exit /b 1
)

echo [py] installing test runner required by UPDATE_AND_VERIFY_NIGHT_CITY.bat...
python -m pip install pytest
if errorlevel 1 (
  echo [ERROR] pytest installation failed. The updater cannot verify this installation without it.
  pause
  exit /b 1
)

echo [browser] installing Playwright Chromium runtime...
python -m playwright install chromium
if errorlevel 1 (
  echo [ERROR] Chromium installation failed. Browser tools cannot run without it.
  pause
  exit /b 1
)

if not exist .env (
  echo [env] creating .env from .env.example...
  copy /Y .env.example .env >nul
)

if not exist data            mkdir data
if not exist data\logs       mkdir data\logs
if not exist data\backups    mkdir data\backups
if not exist data\sandbox    mkdir data\sandbox

echo.
echo [web] checking for Node.js...
where node >nul 2>&1
if errorlevel 1 (
  echo [ERROR] Node.js 18+ was not found on PATH.
  echo         Install Node.js LTS from https://nodejs.org, reopen PowerShell,
  echo         and run setup.bat again. The full NIGHT CITY interface requires Node.js.
  pause
  exit /b 1
)

pushd web
echo [web] installing npm dependencies ^(this can take a minute^)...
call npm install --silent
if errorlevel 1 (
  echo [ERROR] npm install failed.
  popd
  pause
  exit /b 1
)
echo [web] building frontend ^(production bundle^)...
call npm run build
if errorlevel 1 (
  echo [ERROR] npm run build failed.
  popd
  pause
  exit /b 1
)
popd

:done
echo.
echo  ====================================================
echo   Done.
echo     1. Edit .env  ^(usually no cloud key needed for Ollama^)
echo     2. Check config.yaml  ^(local Ollama + permissions^)
echo     3. Optional features: install-optional.bat
  echo     4. Run:  START_NIGHT_CITY.bat
echo  ====================================================
echo.
pause
