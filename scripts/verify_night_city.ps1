$ErrorActionPreference = "Continue"
$ToolNames = @()
$Root = Split-Path -Parent $PSScriptRoot
Set-Location $Root
$env:PYTHONDONTWRITEBYTECODE = "1"

Write-Host ""
Write-Host "============================================================"
Write-Host " NIGHT CITY - read-only environment verification"
Write-Host "============================================================"

function Show-Result([string]$Name, [bool]$Ok, [string]$Detail = "") {
    if ($Ok) {
        Write-Host "[ OK ] $Name $Detail" -ForegroundColor Green
    } else {
        Write-Host "[WARN] $Name $Detail" -ForegroundColor Yellow
    }
}

$Python = Join-Path $Root "venv\Scripts\python.exe"
if (-not (Test-Path $Python)) {
    Show-Result "Python virtual environment" $false "not found; run setup.bat first"
    exit 1
}
Show-Result "Python virtual environment" $true

$ConfigJson = & $Python -c "import json; from jarvis.config import load_config; c=load_config(); print(json.dumps({'model':c.model.model,'endpoint':c.model.endpoint,'provider':c.model.provider,'voice_model':c.voice.piper_model}, ensure_ascii=False))" 2>$null
if ($LASTEXITCODE -ne 0 -or -not $ConfigJson) {
    Show-Result "config.yaml" $false "could not be loaded"
    exit 1
}
$Cfg = $ConfigJson | ConvertFrom-Json
Show-Result "Configuration" $true "provider=$($Cfg.provider), model=$($Cfg.model)"

# Check local Ollama only when the configured endpoint points to this PC.
try {
    $ModelUri = [Uri]$Cfg.endpoint
    if ($ModelUri.Host -in @("localhost", "127.0.0.1", "::1")) {
        $TagsUrl = "$($ModelUri.Scheme)://$($ModelUri.Authority)/api/tags"
        $Tags = Invoke-RestMethod -Uri $TagsUrl -TimeoutSec 4
        $Installed = @($Tags.models | ForEach-Object { $_.name })
        $FoundModel = $Installed -contains $Cfg.model
        Show-Result "Ollama API" $true $TagsUrl
        Show-Result "Configured model in Ollama" $FoundModel $Cfg.model
    } else {
        Show-Result "Local Ollama check" $true "skipped; endpoint is not localhost"
    }
} catch {
    Show-Result "Ollama API" $false "not reachable at the configured local endpoint"
}

# Check the running NIGHT CITY backend and live registries.
try {
    $Health = Invoke-RestMethod -Uri "http://127.0.0.1:7341/api/health" -TimeoutSec 4
    Show-Result "NIGHT CITY backend" ($Health.status -eq "online") "http://127.0.0.1:7341"
    $AgentData = Invoke-RestMethod -Uri "http://127.0.0.1:7341/api/agents" -TimeoutSec 4
    $ToolData = Invoke-RestMethod -Uri "http://127.0.0.1:7341/api/tools" -TimeoutSec 4
    $ToolNames = @($ToolData.tools | ForEach-Object { $_.name })
    Show-Result "Live agent registry" (@($AgentData.agents).Count -gt 0) "$(@($AgentData.agents).Count) agents"
    $UnavailableAgents = @($AgentData.agents | Where-Object { $_.tools_ready -eq $false } | ForEach-Object { $_.name })
    if ($UnavailableAgents.Count -eq 0) {
        Show-Result "Agent tool readiness" $true "all tool-requiring roles have live tools"
    } else {
        Show-Result "Agent tool readiness" $false ("no live allowed tools: " + ($UnavailableAgents -join ", "))
    }
    Show-Result "Live tool registry" (@($ToolData.tools).Count -gt 0) "$(@($ToolData.tools).Count) tools"
} catch {
    Show-Result "NIGHT CITY backend" $false "not running; start it with START_NIGHT_CITY.bat"
}

# Voice features are optional and should fail independently of the text chat.
$VoiceModel = Join-Path $Root $Cfg.voice_model
$VoiceJson = "$VoiceModel.json"
Show-Result "Piper ONNX voice model" (Test-Path $VoiceModel) $VoiceModel
Show-Result "Piper voice config" (Test-Path $VoiceJson) $VoiceJson
$PiperCheck = & $Python -c "import piper; print('available')" 2>$null
Show-Result "Piper Python package" ($LASTEXITCODE -eq 0) $(if ($LASTEXITCODE -eq 0) { "available" } else { "not installed" })
$WhisperCheck = & $Python -c "import faster_whisper; print('available')" 2>$null
Show-Result "Whisper Python package" ($LASTEXITCODE -eq 0) $(if ($LASTEXITCODE -eq 0) { "available" } else { "not installed" })
$MicCheck = & $Python -c "import pyaudio; print('available')" 2>$null
Show-Result "PyAudio microphone backend" ($LASTEXITCODE -eq 0) $(if ($LASTEXITCODE -eq 0) { "available" } else { "not installed" })
$SpeechRecognitionCheck = & $Python -c "import speech_recognition; print('available')" 2>$null
Show-Result "Backend microphone capture" ($LASTEXITCODE -eq 0 -and $MicCheck) $(if ($LASTEXITCODE -eq 0 -and $MicCheck) { "SpeechRecognition + PyAudio available" } else { "optional; browser microphone uses /api/stt and does not require PyAudio" })

# Voice status is authoritative for the actual server TTS provider, not just installed packages.
try {
    $TtsStatus = Invoke-RestMethod -Uri "http://127.0.0.1:7341/api/tts/status" -TimeoutSec 4
    Show-Result "Server TTS" ([bool]$TtsStatus.available) "$($TtsStatus.provider): $($TtsStatus.label)"
    Show-Result "Piper runtime" ([bool]$TtsStatus.providers.piper.available) $TtsStatus.providers.piper.model
} catch {
    Show-Result "Server TTS status" $false "backend is not running or /api/tts/status is unavailable"
}

# Vision dependencies are independent: OCR/screenshot can work without a VLM.
$MssCheck = & $Python -c "import mss; print('available')" 2>$null
Show-Result "Desktop screenshot dependency" ($LASTEXITCODE -eq 0) $(if ($LASTEXITCODE -eq 0) { "mss available" } else { "install with INSTALL_FULL_CAPABILITIES.bat" })
$CvCheck = & $Python -c "import cv2; print('available')" 2>$null
Show-Result "Webcam dependency" ($LASTEXITCODE -eq 0) $(if ($LASTEXITCODE -eq 0) { "opencv-python available" } else { "install with INSTALL_FULL_CAPABILITIES.bat" })
$OcrCheck = & $Python -c "import pytesseract; from PIL import Image; print('available')" 2>$null
Show-Result "OCR Python dependencies" ($LASTEXITCODE -eq 0) $(if ($LASTEXITCODE -eq 0) { "pytesseract + Pillow available" } else { "install with INSTALL_FULL_CAPABILITIES.bat" })
$Tesseract = Get-Command tesseract -ErrorAction SilentlyContinue
Show-Result "Tesseract OCR executable" ($null -ne $Tesseract) $(if ($Tesseract) { $Tesseract.Source } else { "install with install-tesseract.bat" })
$VisionModelReady = $Cfg.model -match "(?i)(-vl|vision|llava|moondream|pixtral|minicpm-v|internvl|gemma3|phi-?3-vision)"
Show-Result "Configured multimodal model" $VisionModelReady $Cfg.model
if ($Installed) {
    Show-Result "Qwen3-VL in Ollama" ($Installed -contains "qwen3-vl:4b") "optional local image-understanding model"
}

# Live web/browser tool checks when the backend is running.
if ($ToolNames.Count -gt 0) {
    Show-Result "Internet search tool" ($ToolNames -contains "web_search")
    Show-Result "Web page fetch tool" ($ToolNames -contains "web_fetch")
    Show-Result "Browser automation tool" ($ToolNames -contains "browser_open")
    $PlaywrightCheck = & $Python -c "import playwright; print('available')" 2>$null
    Show-Result "Playwright Python package" ($LASTEXITCODE -eq 0)
} else {
    Show-Result "Web/browser live tool checks" $false "start NIGHT CITY to inspect the live tool registry"
}

# Check the built frontend.
Show-Result "Built frontend" (Test-Path (Join-Path $Root "web\dist\index.html")) "web\dist\index.html"

# Run backend tests if pytest is installed; suppress bytecode and pytest cache output.
& $Python -m pytest --version *> $null
if ($LASTEXITCODE -eq 0) {
    Write-Host ""
    Write-Host "Running backend tests..."
    & $Python -m pytest -p no:cacheprovider -q tests
    Show-Result "Backend test suite" ($LASTEXITCODE -eq 0)
} else {
    Show-Result "Backend tests" $false "pytest is not installed in the virtual environment"
}

Write-Host ""
Write-Host "Verification finished. This script did not install packages or change project configuration or local runtime data."
