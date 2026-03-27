"""
Verification script to check if all required project files exist.
"""
from pathlib import Path
import sys


def check_file(filepath, description):
    """Check if a file exists and print status."""
    path = Path(filepath)
    if path.exists():
        size = path.stat().st_size
        print(f"✅ {description}")
        print(f"   📄 {filepath} ({size:,} bytes)")
        return True
    else:
        print(f"❌ {description}")
        print(f"   📄 {filepath} (MISSING)")
        return False


def check_directory(dirpath, description):
    """Check if a directory exists and print status."""
    path = Path(dirpath)
    if path.exists() and path.is_dir():
        files = list(path.iterdir())
        print(f"✅ {description}")
        print(f"   📁 {dirpath} ({len(files)} files)")
        return True
    else:
        print(f"❌ {description}")
        print(f"   📁 {dirpath} (MISSING)")
        return False


def main():
    """Verify all project files exist."""
    print("=" * 80)
    print("AutoML System - Project Verification")
    print("=" * 80)
    print()
    
    all_exist = True
    
    # Core configuration files
    print("📋 Configuration Files:")
    print("-" * 80)
    all_exist &= check_file("docker-compose.yml", "Docker Compose configuration")
    all_exist &= check_file(".env.example", "Environment variables template")
    all_exist &= check_file(".gitignore", "Git ignore rules")
    print()
    
    # API service files
    print("🌐 API Service Files:")
    print("-" * 80)
    all_exist &= check_file("api/Dockerfile", "API Dockerfile")
    all_exist &= check_file("api/main.py", "API application")
    all_exist &= check_file("api/requirements.txt", "API dependencies")
    print()
    
    # Worker service files
    print("⚙️  Worker Service Files:")
    print("-" * 80)
    all_exist &= check_file("worker/Dockerfile", "Worker Dockerfile")
    all_exist &= check_file("worker/tasks.py", "Celery tasks")
    all_exist &= check_file("worker/automl_pipeline.py", "AutoML pipeline")
    all_exist &= check_file("worker/data_profiler.py", "Data profiler")
    all_exist &= check_file("worker/reporting.py", "Report generator")
    all_exist &= check_file("worker/deployment_packager.py", "Deployment packager")
    all_exist &= check_file("worker/requirements.txt", "Worker dependencies")
    print()
    
    # Test files
    print("🧪 Test Files:")
    print("-" * 80)
    all_exist &= check_file("tests/__init__.py", "Tests package init")
    all_exist &= check_file("tests/test_api.py", "API unit tests")
    all_exist &= check_file("tests/test_system.py", "Integration tests")
    all_exist &= check_file("tests/requirements-test.txt", "Test dependencies")
    print()
    
    # Documentation files
    print("📚 Documentation Files:")
    print("-" * 80)
    all_exist &= check_file("README.md", "Main documentation")
    all_exist &= check_file("GETTING_STARTED.md", "Setup guide")
    all_exist &= check_file("ARCHITECTURE.md", "Architecture docs")
    all_exist &= check_file("DEPLOYMENT.md", "Deployment guide")
    all_exist &= check_file("TROUBLESHOOTING.md", "Troubleshooting guide")
    all_exist &= check_file("CONTRIBUTING.md", "Contributing guide")
    all_exist &= check_file("QUICK_REFERENCE.md", "Quick reference")
    all_exist &= check_file("PROJECT_SUMMARY.md", "Project summary")
    print()
    
    # Utility scripts
    print("🔧 Utility Scripts:")
    print("-" * 80)
    all_exist &= check_file("start.sh", "Quick start (Linux/Mac)")
    all_exist &= check_file("start.ps1", "Quick start (Windows)")
    all_exist &= check_file("test_api.sh", "API test (Linux/Mac)")
    all_exist &= check_file("test_api.ps1", "API test (Windows)")
    all_exist &= check_file("example_usage.py", "Python client example")
    all_exist &= check_file("visualize_results.py", "Results visualizer")
    all_exist &= check_file("health_check.py", "Health check script")
    print()
    
    # Additional files
    print("📦 Additional Files:")
    print("-" * 80)
    all_exist &= check_file("sample_data.csv", "Sample dataset")
    all_exist &= check_file("LICENSE", "License file")
    all_exist &= check_file("submission.json", "Submission metadata")
    all_exist &= check_file("pytest.ini", "Pytest configuration")
    all_exist &= check_file("Makefile", "Make commands")
    all_exist &= check_file("requirements.txt", "Root requirements")
    print()
    
    # Summary
    print("=" * 80)
    if all_exist:
        print("✅ All required files are present!")
        print("=" * 80)
        print()
        print("Next steps:")
        print("  1. Read GETTING_STARTED.md")
        print("  2. Run: docker-compose up -d")
        print("  3. Run: python health_check.py")
        print("  4. Run: python example_usage.py")
        return 0
    else:
        print("⚠️  Some required files are missing!")
        print("=" * 80)
        print()
        print("Please ensure all files are created correctly.")
        return 1


if __name__ == "__main__":
    sys.exit(main())
