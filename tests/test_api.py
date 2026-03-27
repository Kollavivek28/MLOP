"""
Unit tests for the API service.
"""
import pytest
from fastapi.testclient import TestClient
import sys
import os

# Add the api directory to the path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'api'))

from main import app

client = TestClient(app)


def test_health_check():
    """Test the health check endpoint."""
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "healthy"}


def test_create_job_invalid_task_type():
    """Test job creation with invalid task type."""
    response = client.post(
        "/jobs",
        files={"file": ("test.csv", b"col1,col2\n1,2\n3,4", "text/csv")},
        data={
            "target_column": "col2",
            "task_type": "invalid",
            "time_budget_seconds": 60
        }
    )
    assert response.status_code == 400


def test_create_job_invalid_time_budget():
    """Test job creation with invalid time budget."""
    response = client.post(
        "/jobs",
        files={"file": ("test.csv", b"col1,col2\n1,2\n3,4", "text/csv")},
        data={
            "target_column": "col2",
            "task_type": "classification",
            "time_budget_seconds": 5
        }
    )
    assert response.status_code == 400


def test_get_job_status_not_found():
    """Test getting status of non-existent job."""
    response = client.get("/jobs/nonexistent-job-id")
    assert response.status_code == 404


def test_get_job_results_not_found():
    """Test getting results of non-existent job."""
    response = client.get("/jobs/nonexistent-job-id/results")
    assert response.status_code == 404


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
