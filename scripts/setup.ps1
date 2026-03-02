# TaxGPT Chatbot - Setup Script (PowerShell)
# Run: .\scripts\setup.ps1

$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot\..

Write-Host "=== TaxGPT Chatbot Setup ===" -ForegroundColor Cyan

# Check Python
if (-not (Get-Command python -ErrorAction SilentlyContinue)) {
    Write-Host "ERROR: Python not found. Please install Python 3.10+ from https://www.python.org/downloads/" -ForegroundColor Red
    Write-Host "  Make sure to check 'Add Python to PATH' during installation." -ForegroundColor Yellow
    exit 1
}

$pyVersion = python --version
Write-Host "Found $pyVersion" -ForegroundColor Green

# Create venv
if (-not (Test-Path venv)) {
    Write-Host "Creating virtual environment..." -ForegroundColor Cyan
    python -m venv venv
}

# Activate and install
Write-Host "Installing dependencies..." -ForegroundColor Cyan
& .\venv\Scripts\Activate.ps1
pip install -r requirements.txt

Write-Host ""
Write-Host "Setup complete. Next steps:" -ForegroundColor Green
Write-Host "  1. Install Ollama from https://ollama.ai and run: ollama run llama3.2"
Write-Host "  2. Start the API: .\scripts\run.ps1"
Write-Host "  3. Open http://localhost:8000 in your browser"
