"""
Python example for using the AutoML API
"""
import requests
import json
import time
import pandas as pd
from pathlib import Path


class AutoMLClient:
    """Client for interacting with the AutoML API."""
    
    def __init__(self, base_url="http://localhost:8000"):
        """Initialize the client."""
        self.base_url = base_url
    
    def health_check(self):
        """Check if the API is healthy."""
        response = requests.get(f"{self.base_url}/health")
        return response.status_code == 200
    
    def submit_job(self, csv_file_path, target_column, task_type, time_budget_seconds=300):
        """
        Submit a new AutoML job.
        
        Args:
            csv_file_path: Path to the CSV file
            target_column: Name of the target column
            task_type: 'classification' or 'regression'
            time_budget_seconds: Time budget for AutoML search
        
        Returns:
            dict: Response with job_id and status
        """
        with open(csv_file_path, 'rb') as f:
            files = {'file': f}
            data = {
                'target_column': target_column,
                'task_type': task_type,
                'time_budget_seconds': time_budget_seconds
            }
            response = requests.post(f"{self.base_url}/jobs", files=files, data=data)
        
        if response.status_code == 202:
            return response.json()
        else:
            raise Exception(f"Failed to submit job: {response.status_code} - {response.text}")
    
    def get_job_status(self, job_id):
        """
        Get the status of a job.
        
        Args:
            job_id: The job ID
        
        Returns:
            dict: Status information
        """
        response = requests.get(f"{self.base_url}/jobs/{job_id}")
        
        if response.status_code == 200:
            return response.json()
        else:
            raise Exception(f"Failed to get status: {response.status_code} - {response.text}")
    
    def get_job_results(self, job_id):
        """
        Get the results of a completed job.
        
        Args:
            job_id: The job ID
        
        Returns:
            dict: Results information
        """
        response = requests.get(f"{self.base_url}/jobs/{job_id}/results")
        
        if response.status_code == 200:
            return response.json()
        else:
            raise Exception(f"Failed to get results: {response.status_code} - {response.text}")
    
    def wait_for_completion(self, job_id, max_wait_seconds=3600, poll_interval=10):
        """
        Wait for a job to complete.
        
        Args:
            job_id: The job ID
            max_wait_seconds: Maximum time to wait
            poll_interval: Time between status checks
        
        Returns:
            dict: Final status information
        """
        start_time = time.time()
        
        while time.time() - start_time < max_wait_seconds:
            status_info = self.get_job_status(job_id)
            status = status_info['status']
            
            print(f"Status: {status} (elapsed: {int(time.time() - start_time)}s)")
            
            if status in ['SUCCESS', 'FAILED', 'FAILURE']:
                return status_info
            
            time.sleep(poll_interval)
        
        raise TimeoutError(f"Job did not complete within {max_wait_seconds} seconds")


def example_classification():
    """Example: Classification task."""
    print("=" * 80)
    print("Example: Classification Task")
    print("=" * 80)
    
    # Initialize client
    client = AutoMLClient()
    
    # Check health
    if not client.health_check():
        print("❌ API is not healthy. Make sure services are running.")
        return
    
    print("✅ API is healthy\n")
    
    # Submit job
    print("Submitting classification job...")
    job = client.submit_job(
        csv_file_path="sample_data.csv",
        target_column="target",
        task_type="classification",
        time_budget_seconds=180  # 3 minutes
    )
    
    job_id = job['job_id']
    print(f"✅ Job submitted: {job_id}\n")
    
    # Wait for completion
    print("Waiting for job to complete...")
    status_info = client.wait_for_completion(job_id, poll_interval=10)
    
    if status_info['status'] == 'SUCCESS':
        print("\n✅ Job completed successfully!\n")
        
        # Get results
        results = client.get_job_results(job_id)
        print("Results:")
        print(f"  Best Model: {results['best_model_name']}")
        print(f"  Score: {results['best_model_score']:.4f}")
        print(f"  Metric: {results['evaluation_metric']}")
        print(f"  MLflow Run: {results['mlflow_run_id']}")
        print(f"\nView outputs in: output/{job_id}/")
        print(f"View in MLflow: http://localhost:5000")
    else:
        print(f"\n❌ Job failed with status: {status_info['status']}")


def example_regression():
    """Example: Regression task."""
    print("=" * 80)
    print("Example: Regression Task")
    print("=" * 80)
    
    # Create sample regression dataset
    from sklearn.datasets import make_regression
    
    X, y = make_regression(n_samples=300, n_features=10, noise=10, random_state=42)
    df = pd.DataFrame(X, columns=[f'feature_{i}' for i in range(10)])
    df['target'] = y
    df.to_csv('regression_data.csv', index=False)
    print("✅ Created sample regression dataset\n")
    
    # Initialize client
    client = AutoMLClient()
    
    # Submit job
    print("Submitting regression job...")
    job = client.submit_job(
        csv_file_path="regression_data.csv",
        target_column="target",
        task_type="regression",
        time_budget_seconds=180
    )
    
    job_id = job['job_id']
    print(f"✅ Job submitted: {job_id}\n")
    
    # Wait for completion
    print("Waiting for job to complete...")
    status_info = client.wait_for_completion(job_id, poll_interval=10)
    
    if status_info['status'] == 'SUCCESS':
        print("\n✅ Job completed successfully!\n")
        
        # Get results
        results = client.get_job_results(job_id)
        print("Results:")
        print(f"  Best Model: {results['best_model_name']}")
        print(f"  Score: {results['best_model_score']:.4f}")
        print(f"  Metric: {results['evaluation_metric']}")
        print(f"\nView outputs in: output/{job_id}/")
    else:
        print(f"\n❌ Job failed with status: {status_info['status']}")


if __name__ == "__main__":
    import sys
    
    if len(sys.argv) > 1 and sys.argv[1] == 'regression':
        example_regression()
    else:
        example_classification()
