# TaxGPT Chatbot - Run Script (PowerShell)
# Run: .\scripts\run.ps1

Set-Location $PSScriptRoot\..

if (-not (Test-Path venv)) {
    Write-Host "Run setup first: .\scripts\setup.ps1" -ForegroundColor Red
    exit 1
}

& .\venv\Scripts\Activate.ps1
python main.py --mode api
