$ErrorActionPreference = "Stop"

$projectRoot = Split-Path -Parent $MyInvocation.MyCommand.Path
$python = Join-Path $projectRoot ".venv\Scripts\python.exe"

Set-Location $projectRoot
$env:HF_HUB_DISABLE_XET = "1"

if (-not (Test-Path $python)) {
    python -m venv .venv
}

if (-not (Get-Command ffmpeg.exe -ErrorAction SilentlyContinue) -and -not (Test-Path "C:\ffmpeg\bin\ffmpeg.exe")) {
    throw "ffmpeg.exe not found. Put ffmpeg.exe in the project directory or add ffmpeg to PATH."
}

if (-not (Get-Command ffprobe.exe -ErrorAction SilentlyContinue) -and -not (Test-Path "C:\ffmpeg\bin\ffprobe.exe")) {
    throw "ffprobe.exe not found. Put ffprobe.exe in the project directory or add ffmpeg to PATH."
}

& $python -m pip install --upgrade -r .\requirements.txt
& $python .\download_models.py
& $python -m PyInstaller --noconfirm --clean .\AudioToText.spec

$exePath = Join-Path $projectRoot "dist\AudioToText\AudioToText.exe"
Write-Host "Done: $exePath"
