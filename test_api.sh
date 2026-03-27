#!/bin/bash
# Quick test script using curl

echo "AutoML System - Quick Test"
echo "=========================="
echo ""

API_URL="http://localhost:8000"

# Check if API is healthy
echo "Checking API health..."
curl -s "$API_URL/health" | jq .
if [ $? -ne 0 ]; then
    echo "❌ API is not responding. Make sure services are running."
    exit 1
fi

echo "✅ API is healthy"
echo ""

# Submit a test job
echo "Submitting test job..."
RESPONSE=$(curl -s -X POST "$API_URL/jobs" \
  -F "file=@sample_data.csv" \
  -F "target_column=target" \
  -F "task_type=classification" \
  -F "time_budget_seconds=120")

echo "$RESPONSE" | jq .

JOB_ID=$(echo "$RESPONSE" | jq -r .job_id)

if [ "$JOB_ID" == "null" ] || [ -z "$JOB_ID" ]; then
    echo "❌ Failed to submit job"
    exit 1
fi

echo "✅ Job submitted: $JOB_ID"
echo ""

# Poll for status
echo "Polling job status..."
for i in {1..60}; do
    STATUS_RESPONSE=$(curl -s "$API_URL/jobs/$JOB_ID")
    STATUS=$(echo "$STATUS_RESPONSE" | jq -r .status)
    
    echo "[$i] Status: $STATUS"
    
    if [ "$STATUS" == "SUCCESS" ]; then
        echo "✅ Job completed successfully!"
        break
    elif [ "$STATUS" == "FAILED" ] || [ "$STATUS" == "FAILURE" ]; then
        echo "❌ Job failed!"
        exit 1
    fi
    
    sleep 10
done

echo ""

# Get results
echo "Fetching results..."
RESULTS=$(curl -s "$API_URL/jobs/$JOB_ID/results")
echo "$RESULTS" | jq .

echo ""
echo "✅ Test completed! Check output/$JOB_ID/ for all artifacts."
