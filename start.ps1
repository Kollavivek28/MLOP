# AutoML System - Quick Start (PowerShell)

Write-Host "================================" -ForegroundColor Cyan
Write-Host "AutoML System - Quick Start" -ForegroundColor Cyan
Write-Host "================================" -ForegroundColor Cyan
Write-Host ""

# Check if Docker is running
try {
    docker info | Out-Null
    Write-Host "✅ Docker is running" -ForegroundColor Green
} catch {
    Write-Host "❌ Docker is not running. Please start Docker and try again." -ForegroundColor Red
    exit 1
}

Write-Host ""

# Check if .env exists, if not copy from .env.example
if (-not (Test-Path .env)) {
    Write-Host "Creating .env file from .env.example..." -ForegroundColor Yellow
    Copy-Item .env.example .env
    Write-Host "✅ .env file created" -ForegroundColor Green
} else {
    Write-Host "✅ .env file exists" -ForegroundColor Green
}

Write-Host ""
Write-Host "Starting services with Docker Compose..." -ForegroundColor Yellow
Write-Host "This may take a few minutes on first run..." -ForegroundColor Yellow
Write-Host ""

docker-compose up --build -d

Write-Host ""
Write-Host "Waiting for services to be healthy..." -ForegroundColor Yellow
Write-Host ""

Start-Sleep -Seconds 30

Write-Host ""
Write-Host "================================" -ForegroundColor Cyan
Write-Host "Services Status:" -ForegroundColor Cyan
Write-Host "================================" -ForegroundColor Cyan
docker-compose ps
Write-Host ""

# Check if API is responding
try {
    $response = Invoke-WebRequest -Uri http://localhost:8000/health -UseBasicParsing -TimeoutSec 5
    Write-Host "✅ API is healthy: http://localhost:8000" -ForegroundColor Green
    Write-Host "✅ API Docs: http://localhost:8000/docs" -ForegroundColor Green
} catch {
    Write-Host "⚠️  API is not responding yet. Wait a moment and check: http://localhost:8000/health" -ForegroundColor Yellow
}

# Check if MLflow is responding
try {
    $response = Invoke-WebRequest -Uri http://localhost:5000/health -UseBasicParsing -TimeoutSec 5
    Write-Host "✅ MLflow is healthy: http://localhost:5000" -ForegroundColor Green
} catch {
    Write-Host "⚠️  MLflow is not responding yet. Wait a moment and check: http://localhost:5000/health" -ForegroundColor Yellow
}

Write-Host ""
Write-Host "================================" -ForegroundColor Cyan
Write-Host "Next Steps:" -ForegroundColor Cyan
Write-Host "================================" -ForegroundColor Cyan
Write-Host "1. View logs: docker-compose logs -f"
Write-Host "2. Run test: python tests/test_system.py"
Write-Host "3. Stop services: docker-compose down"
Write-Host ""
