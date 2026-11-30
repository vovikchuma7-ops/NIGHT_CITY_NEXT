@echo off
setlocal EnableExtensions
cd /d "%~dp0"

echo ============================================================
echo NIGHT CITY - UPDATE + FULL LOCAL VERIFICATION
echo ============================================================
echo.
echo This updates only the current repair branch.
echo It does NOT merge or modify main.
echo.
if not exist ".git" (
  echo [ERROR] Git repository metadata was not found in this folder.
  echo Open this script from the C:\NIGHT_CITY_NEXT project root.
  pause
  exit /b 1
)

set "GIT=%LOCALAPPDATA%\GitHubDesktop\app-3.7.1\resources\app\git\cmd\git.exe"
if not exist "%GIT%" set "GIT=git"

echo [1/4] Detecting and updating the current repair branch...
for /f "delims=" %%B in ('"%GIT%" branch --show-current') do set "CURRENT_BRANCH=%%B"
if not defined CURRENT_BRANCH (
  echo [ERROR] Could not detect the current Git branch.
  goto failed
)
if /i not "%CURRENT_BRANCH:~0,7%"=="repair/" (
  echo [ERROR] Current branch is "%CURRENT_BRANCH%".
  echo This updater only runs on repair/* branches; main will not be changed.
  goto failed
)
echo Current branch: %CURRENT_BRANCH%
"%GIT%" pull --ff-only origin "%CURRENT_BRANCH%"
if errorlevel 1 goto failed

echo.
echo [2/4] Running backend tests...
if not exist "venv\Scripts\python.exe" (
  echo [ERROR] Project Python environment is missing. Run INSTALL_NIGHT_CITY.bat first.
  goto failed
)
"venv\Scripts\python.exe" -m pytest -q tests
if errorlevel 1 goto failed

echo.
echo [3/4] Building the frontend...
if not exist "web\package.json" (
  echo [ERROR] Frontend package.json was not found.
  goto failed
)
pushd web
call npm run build
set "BUILD_RESULT=%ERRORLEVEL%"
popd
if not "%BUILD_RESULT%"=="0" goto failed

echo.
echo [4/4] Checking repository status...
"%GIT%" --no-pager log -1 --format="Installed commit: %%h %%s"
"%GIT%" status --short --branch

echo.
echo ============================================================
echo UPDATE AND VERIFICATION COMPLETED
echo ============================================================
echo Restart NIGHT CITY with START_NIGHT_CITY.bat.
echo For optional webcam/OCR/voice-agent dependencies, run
echo INSTALL_FULL_CAPABILITIES.bat separately.
echo.
pause
endlocal
exit /b 0

:failed
echo.
echo [ERROR] Update or verification did not complete.
echo Read the error above. No automatic merge or reset was performed.
echo.
pause
endlocal
exit /b 1
