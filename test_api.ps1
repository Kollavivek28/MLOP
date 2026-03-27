# AutoML System - Quick Test (PowerShell)

Write-Host "AutoML System - Quick Test" -ForegroundColor Cyan
Write-Host "==========================" -ForegroundColor Cyan
Write-Host ""

$API_URL = "http://localhost:8000"

# Check if API is healthy  
Write-Host "Checking API health..." -ForegroundColor Yellow
try {
    $health = Invoke-RestMethod -Uri "$API_URL/health" -Method Get
    Write-Host "✅ API is healthy" -ForegroundColor Green
    Write-Host ""
} catch {
    Write-Host "❌ API is not responding. Make sure services are running." -ForegroundColor Red
    Write-Host "Run: docker-compose up -d" -ForegroundColor Yellow
    exit 1
}

# Submit a test job
Write-Host "Submitting test job..." -ForegroundColor Yellow

$filePath = "sample_data.csv"
if (-not (Test-Path $filePath)) {
    Write-Host "❌ Sample data file not found: $filePath" -ForegroundColor Red
    exit 1
}

$form = @{
    file = Get-Item -Path $filePath
    target_column = 'target'
    task_type = 'classification'
    time_budget_seconds = '120'
}

try {
    $response = Invoke-RestMethod -Uri "$API_URL/jobs" -Method Post -Form $form
    Write-Host "✅ Job submitted: $($response.job_id)" -ForegroundColor Green
    $JOB_ID = $response.job_id
} catch {
    Write-Host "❌ Failed to submit job" -ForegroundColor Red
    Write-Host $_.Exception.Message -ForegroundColor Red
    exit 1
}

Write-Host ""

# Poll for status
Write-Host "Polling job status (this may take a few minutes)..." -ForegroundColor Yellow
$maxAttempts = 60
$attempt = 0

while ($attempt -lt $maxAttempts) {
    $attempt++
    
    try {
        $statusResponse = Invoke-RestMethod -Uri "$API_URL/jobs/$JOB_ID" -Method Get
        $status = $statusResponse.status
        
        Write-Host "[$attempt] Status: $status" -ForegroundColor Cyan
        
        if ($status -eq "SUCCESS") {
            Write-Host "✅ Job completed successfully!" -ForegroundColor Green
            break
        } elseif ($status -eq "FAILED" -or $status -eq "FAILURE") {
            Write-Host "❌ Job failed!" -ForegroundColor Red
            exit 1
        }
    } catch {
        Write-Host "⚠️  Error checking status: $($_.Exception.Message)" -ForegroundColor Yellow
    }
    
    Start-Sleep -Seconds 10
}

if ($attempt -ge $maxAttempts) {
    Write-Host "⚠️  Job did not complete within the expected time" -ForegroundColor Yellow
    exit 1
}

Write-Host ""

# Get results
Write-Host "Fetching results..." -ForegroundColor Yellow
try {
    $results = Invoke-RestMethod -Uri "$API_URL/jobs/$JOB_ID/results" -Method Get
    Write-Host "Best Model: $($results.best_model_name)" -ForegroundColor Green
    Write-Host "Score: $($results.best_model_score)" -ForegroundColor Green
    Write-Host "Metric: $($results.evaluation_metric)" -ForegroundColor Green
    Write-Host "MLflow Run ID: $($results.mlflow_run_id)" -ForegroundColor Green
} catch {
    Write-Host "❌ Failed to fetch results" -ForegroundColor Red
    Write-Host $_.Exception.Message -ForegroundColor Red
    exit 1
}

Write-Host ""
Write-Host "✅ Test completed! Check output/$JOB_ID/ for all artifacts." -ForegroundColor Green
Write-Host ""
Write-Host "View the summary report:" -ForegroundColor Cyan
Write-Host "  output/$JOB_ID/summary_report.html" -ForegroundColor White
Write-Host ""
Write-Host "View MLflow experiments:" -ForegroundColor Cyan
Write-Host "  http://localhost:5000" -ForegroundColor White
