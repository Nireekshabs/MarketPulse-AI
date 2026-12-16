$ErrorActionPreference = 'Stop'

Set-Location $PSScriptRoot

$Python = Join-Path $PSScriptRoot '..\.venv\Scripts\python.exe'

Write-Host "========================================" -ForegroundColor Cyan
Write-Host " MARKETPULSE - STOCK INTELLIGENCE" -ForegroundColor Cyan
Write-Host "========================================" -ForegroundColor Cyan

# Check virtual environment

if (-not (Test-Path $Python)) {
    Write-Host "Virtual environment not found." -ForegroundColor Red
    exit 1
}

$Python = (Resolve-Path $Python).Path

# Check database

if (-not (Test-Path "marketpulse.db")) {

    Write-Host "Initializing SQLite database..." -ForegroundColor Yellow

    & $Python database.py

    if ($LASTEXITCODE -ne 0) {
        throw "Database initialization failed."
    }
}

# Start FastAPI backend

Write-Host "Starting FastAPI backend..." -ForegroundColor Green

$Backend = Start-Process `
    -FilePath $Python `
    -ArgumentList "-m", "uvicorn", "backend:app", "--port", "8000" `
    -WorkingDirectory $PSScriptRoot `
    -PassThru

try {

    # Wait for backend connection

    $Ready = $false

    for ($i = 0; $i -lt 30; $i++) {

        try {

            $Health = Invoke-RestMethod `
                -Uri "http://127.0.0.1:8000/health" `
                -TimeoutSec 2

            if ($Health.status -eq "healthy") {
                $Ready = $true
                break
            }

        } catch {
            Start-Sleep -Seconds 1
        }
    }

    if (-not $Ready) {
        throw "Backend failed to start."
    }

    Write-Host "FastAPI Connected" -ForegroundColor Green
    Write-Host "SQLite Connected" -ForegroundColor Green

    Write-Host "Starting Streamlit frontend..." -ForegroundColor Cyan

    Write-Host "Backend: http://127.0.0.1:8000/docs"
    Write-Host "Frontend: http://localhost:8501"

    & $Python -m streamlit run app.py --server.port 8501

} finally {

    if (-not $Backend.HasExited) {

        Stop-Process -Id $Backend.Id -ErrorAction SilentlyContinue

    }

    Write-Host "MarketPulse stopped." -ForegroundColor Yellow
}