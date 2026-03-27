"""
Utility script to visualize AutoML results from a completed job.
"""
import sys
import pickle
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path


def visualize_results(job_id, output_dir="output"):
    """
    Visualize the results of a completed AutoML job.
    
    Args:
        job_id: The job ID
        output_dir: Base output directory
    """
    job_path = Path(output_dir) / job_id
    
    if not job_path.exists():
        print(f"❌ Job directory not found: {job_path}")
        return
    
    print("=" * 80)
    print(f"AutoML Results Visualization - Job {job_id}")
    print("=" * 80)
    print()
    
    # 1. Load and display results
    results_file = job_path / "results.txt"
    if results_file.exists():
        print("📊 Results Summary:")
        print("-" * 80)
        with open(results_file, "r") as f:
            print(f.read())
        print()
    
    # 2. Display leaderboard
    leaderboard_file = job_path / "leaderboard.csv"
    if leaderboard_file.exists():
        print("🏆 Model Leaderboard (Top 10):")
        print("-" * 80)
        df = pd.read_csv(leaderboard_file)
        print(df.head(10).to_string(index=False))
        print()
        print(f"Total models evaluated: {len(df)}")
        print(f"Unique model types: {df['model_type'].nunique()}")
        print()
    
    # 3. Model information
    model_file = job_path / "best_model.pkl"
    if model_file.exists():
        print("🤖 Best Model:")
        print("-" * 80)
        try:
            with open(model_file, "rb") as f:
                model = pickle.load(f)
            print(f"Model type: {type(model).__name__}")
            print(f"Model size: {model_file.stat().st_size / 1024:.2f} KB")
            print()
        except Exception as e:
            print(f"Could not load model: {e}")
            print()
    
    # 4. Available artifacts
    print("📁 Generated Artifacts:")
    print("-" * 80)
    artifacts = [
        ('data_profile.html', '📈 Data Profile Report'),
        ('summary_report.html', '📋 Summary Report'),
        ('feature_importance.png', '📊 Feature Importance Plot'),
        ('shap_summary.png', '🔍 SHAP Explainability Plot'),
        ('best_model.pkl', '💾 Best Model (Pickle)'),
        ('leaderboard.csv', '🏆 Model Leaderboard'),
        ('deployment/', '🚀 Deployment Package'),
    ]
    
    for artifact_path, description in artifacts:
        full_path = job_path / artifact_path
        if full_path.exists():
            print(f"✅ {description}")
            print(f"   {full_path}")
        else:
            print(f"❌ {description} (missing)")
    
    print()
    
    # 5. Deployment info
    deployment_dir = job_path / "deployment"
    if deployment_dir.exists():
        print("🚀 Deployment Package:")
        print("-" * 80)
        print("To deploy the model:")
        print(f"  cd {deployment_dir}")
        print("  docker build -t automl-model .")
        print("  docker run -p 8080:8080 automl-model")
        print()
        print("Then make predictions:")
        print("  curl -X POST http://localhost:8080/predict \\")
        print("    -H 'Content-Type: application/json' \\")
        print("    -d '{\"data\": [{...}]}'")
        print()
    
    # 6. MLflow info
    print("🔬 MLflow Tracking:")
    print("-" * 80)
    print(f"Experiment name: automl-job-{job_id}")
    print("View in MLflow UI: http://localhost:5000")
    print()
    
    print("=" * 80)
    print("✅ Visualization complete!")
    print("=" * 80)


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python visualize_results.py <job_id>")
        print()
        print("Example:")
        print("  python visualize_results.py 550e8400-e29b-41d4-a716-446655440000")
        sys.exit(1)
    
    job_id = sys.argv[1]
    visualize_results(job_id)
