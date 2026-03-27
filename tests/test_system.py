"""
Sample test script to verify the AutoML system works end-to-end.
"""
import requests
import time
import json
import pandas as pd
from sklearn.datasets import make_classification, make_regression


def create_sample_dataset(task_type='classification', filename='sample_data.csv'):
    """Create a sample dataset for testing."""
    if task_type == 'classification':
        X, y = make_classification(
            n_samples=500,
            n_features=20,
            n_informative=15,
            n_redundant=5,
            n_classes=3,
            random_state=42
        )
        feature_names = [f'feature_{i}' for i in range(20)]
        df = pd.DataFrame(X, columns=feature_names)
        df['target'] = y
    else:
        X, y = make_regression(
            n_samples=500,
            n_features=20,
            n_informative=15,
            random_state=42
        )
        feature_names = [f'feature_{i}' for i in range(20)]
        df = pd.DataFrame(X, columns=feature_names)
        df['target'] = y
    
    df.to_csv(filename, index=False)
    print(f"Created sample {task_type} dataset: {filename}")
    return filename


def test_automl_system(base_url='http://localhost:8000'):
    """Test the AutoML system end-to-end."""
    
    print("=" * 80)
    print("AutoML System End-to-End Test")
    print("=" * 80)
    
    # Step 1: Create sample dataset
    print("\n[1/5] Creating sample dataset...")
    dataset_file = create_sample_dataset('classification', 'test_data.csv')
    
    # Step 2: Submit job
    print("\n[2/5] Submitting AutoML job...")
    with open(dataset_file, 'rb') as f:
        files = {'file': f}
        data = {
            'target_column': 'target',
            'task_type': 'classification',
            'time_budget_seconds': 120  # 2 minutes for quick test
        }
        response = requests.post(f"{base_url}/jobs", files=files, data=data)
    
    if response.status_code != 202:
        print(f"❌ Failed to submit job: {response.status_code}")
        print(response.text)
        return False
    
    job_info = response.json()
    job_id = job_info['job_id']
    print(f"✅ Job submitted successfully!")
    print(f"   Job ID: {job_id}")
    print(f"   Status: {job_info['status']}")
    
    # Step 3: Poll for status
    print("\n[3/5] Waiting for job to complete...")
    max_wait = 600  # 10 minutes max
    start_time = time.time()
    
    while time.time() - start_time < max_wait:
        response = requests.get(f"{base_url}/jobs/{job_id}")
        if response.status_code != 200:
            print(f"❌ Failed to get status: {response.status_code}")
            return False
        
        status_info = response.json()
        status = status_info['status']
        
        print(f"   Status: {status} (elapsed: {int(time.time() - start_time)}s)")
        
        if status == 'SUCCESS':
            print("✅ Job completed successfully!")
            break
        elif status == 'FAILURE' or status == 'FAILED':
            print("❌ Job failed!")
            return False
        
        time.sleep(10)  # Check every 10 seconds
    else:
        print("❌ Job timed out!")
        return False
    
    # Step 4: Get results
    print("\n[4/5] Fetching results...")
    response = requests.get(f"{base_url}/jobs/{job_id}/results")
    
    if response.status_code != 200:
        print(f"❌ Failed to get results: {response.status_code}")
        print(response.text)
        return False
    
    results = response.json()
    print("✅ Results retrieved successfully!")
    print(f"   Best Model: {results['best_model_name']}")
    print(f"   Score: {results['best_model_score']:.4f}")
    print(f"   Metric: {results['evaluation_metric']}")
    print(f"   MLflow Run ID: {results['mlflow_run_id']}")
    
    # Step 5: Verify outputs
    print("\n[5/5] Verifying output artifacts...")
    expected_files = [
        'data_profile.html',
        'best_model.pkl',
        'leaderboard.csv',
        'feature_importance.png',
        'shap_summary.png',
        'summary_report.html',
        'deployment/model.pkl',
        'deployment/main.py',
        'deployment/requirements.txt',
        'deployment/Dockerfile'
    ]
    
    import os
    output_dir = f"output/{job_id}"
    
    all_exist = True
    for file in expected_files:
        filepath = os.path.join(output_dir, file)
        if os.path.exists(filepath):
            print(f"   ✅ {file}")
        else:
            print(f"   ❌ {file} (missing)")
            all_exist = False
    
    if all_exist:
        print("\n" + "=" * 80)
        print("🎉 All tests passed! AutoML system is working correctly.")
        print("=" * 80)
        return True
    else:
        print("\n" + "=" * 80)
        print("⚠️  Some output files are missing.")
        print("=" * 80)
        return False


if __name__ == "__main__":
    success = test_automl_system()
    exit(0 if success else 1)
