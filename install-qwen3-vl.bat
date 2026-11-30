@echo off
setlocal
cd /d "%~dp0"

echo ============================================================
echo NIGHT CITY - optional local vision model
echo ============================================================
echo This downloads qwen3-vl:4b (about 3.3 GB).
echo It supports image input, but uses more RAM than qwen3:4b.
echo Ollama 0.12.7 or newer is required.
echo The download is optional; the current chat model will not be
echo changed unless you explicitly approve the second prompt.
echo.
where ollama >nul 2>nul
if errorlevel 1 (
  echo [ERROR] Ollama is not on PATH. Install/update Ollama first.
  pause
  exit /b 1
)

powershell -NoProfile -Command "$v=(ollama --version 2>&1 | Out-String); $m=[regex]::Match($v,'(\d+\.\d+\.\d+)'); if(-not $m.Success -or [version]$m.Groups[1].Value -lt [version]'0.12.7'){Write-Error 'Ollama 0.12.7 or newer is required'; exit 1}"
if errorlevel 1 (
  echo [ERROR] Update Ollama to version 0.12.7 or newer, then retry.
  pause
  exit /b 1
)

choice /C YN /M "Download qwen3-vl:4b now (about 3.3 GB)"
if errorlevel 2 exit /b 0

ollama pull qwen3-vl:4b
if errorlevel 1 (
  echo [ERROR] Model download failed. Check that Ollama is running and internet is available.
  pause
  exit /b 1
)

echo.
echo [OK] qwen3-vl:4b is installed in Ollama.
echo.
choice /C YN /M "Switch config.yaml from qwen3:4b to qwen3-vl:4b"
if errorlevel 2 (
  echo Model installed but current configuration was left unchanged.
  pause
  exit /b 0
)

powershell -NoProfile -Command "$p='config.yaml'; $raw=Get-Content $p -Raw; $pattern='(?m)^(\s*model:\s*)qwen3:4b(\s*(?:#.*)?)$'; if(-not [regex]::IsMatch($raw,$pattern)){Write-Error 'Expected model: qwen3:4b was not found; config left unchanged'; exit 2}; New-Item -ItemType Directory -Force -Path 'backups' | Out-Null; $backup='backups\config_before_qwen3_vl_'+(Get-Date -Format 'yyyyMMdd_HHmmss')+'.yaml'; Copy-Item $p $backup; $updated=[regex]::Replace($raw,$pattern,'$1qwen3-vl:4b$2',1); [IO.File]::WriteAllText($p,$updated,[Text.UTF8Encoding]::new($false)); Write-Host ('Config updated. Backup: '+$backup)"
if errorlevel 1 (
  echo [ERROR] Model is installed, but config was not changed.
  pause
  exit /b 1
)

echo.
echo [OK] NIGHT CITY will use qwen3-vl:4b after restart.
echo This enables image understanding through the same local Ollama endpoint.
echo To revert, restore the backup file printed above.
pause
