#!/bin/bash

echo "================================"
echo "AutoML System - Quick Start"
echo "================================"
echo ""

# Check if Docker is running
if ! docker info > /dev/null 2>&1; then
    echo "❌ Docker is not running. Please start Docker and try again."
    exit 1
fi

echo "✅ Docker is running"
echo ""

# Check if .env exists, if not copy from .env.example
if [ ! -f .env ]; then
    echo "Creating .env file from .env.example..."
    cp .env.example .env
    echo "✅ .env file created"
else
    echo "✅ .env file exists"
fi

echo ""
echo "Starting services with Docker Compose..."
echo "This may take a few minutes on first run..."
echo ""

docker-compose up --build -d

echo ""
echo "Waiting for services to be healthy..."
echo ""

# Wait for services to be healthy
max_wait=120
elapsed=0
while [ $elapsed -lt $max_wait ]; do
    if docker-compose ps | grep -q "unhealthy"; then
        echo "⏳ Services starting... (${elapsed}s)"
        sleep 5
        elapsed=$((elapsed + 5))
    else
        break
    fi
done

echo ""
echo "================================"
echo "Services Status:"
echo "================================"
docker-compose ps
echo ""

# Check if API is responding
if curl -s http://localhost:8000/health > /dev/null; then
    echo "✅ API is healthy: http://localhost:8000"
    echo "✅ API Docs: http://localhost:8000/docs"
else
    echo "⚠️  API is not responding yet. Wait a moment and check: http://localhost:8000/health"
fi

# Check if MLflow is responding
if curl -s http://localhost:5000/health > /dev/null; then
    echo "✅ MLflow is healthy: http://localhost:5000"
else
    echo "⚠️  MLflow is not responding yet. Wait a moment and check: http://localhost:5000/health"
fi

echo ""
echo "================================"
echo "Next Steps:"
echo "================================"
echo "1. View logs: docker-compose logs -f"
echo "2. Run test: python tests/test_system.py"
echo "3. Stop services: docker-compose down"
echo ""
