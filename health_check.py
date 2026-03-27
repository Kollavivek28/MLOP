"""
Health check script to verify all services are running correctly.
"""
import requests
import sys
import time


def check_service(name, url, timeout=5):
    """Check if a service is healthy."""
    try:
        response = requests.get(url, timeout=timeout)
        if response.status_code == 200:
            print(f"✅ {name} is healthy")
            return True
        else:
            print(f"⚠️  {name} returned status {response.status_code}")
            return False
    except requests.exceptions.ConnectionError:
        print(f"❌ {name} is not reachable")
        return False
    except requests.exceptions.Timeout:
        print(f"❌ {name} timed out")
        return False
    except Exception as e:
        print(f"❌ {name} error: {e}")
        return False


def main():
    """Run health checks on all services."""
    print("=" * 80)
    print("AutoML System - Health Check")
    print("=" * 80)
    print()
    
    services = [
        ("API Service", "http://localhost:8000/health"),
        ("MLflow Service", "http://localhost:5000/health"),
    ]
    
    all_healthy = True
    
    for name, url in services:
        healthy = check_service(name, url)
        if not healthy:
            all_healthy = False
        time.sleep(0.5)
    
    print()
    
    # Check Redis indirectly by trying to connect
    print("Checking Redis...")
    try:
        import redis
        r = redis.Redis(host='localhost', port=6379, db=0, socket_timeout=5)
        r.ping()
        print("✅ Redis is healthy")
    except ImportError:
        print("⚠️  Redis check skipped (redis-py not installed)")
        print("   Install with: pip install redis")
    except Exception as e:
        print(f"❌ Redis connection failed: {e}")
        all_healthy = False
    
    print()
    print("=" * 80)
    
    if all_healthy:
        print("✅ All services are healthy!")
        print("=" * 80)
        print()
        print("You can now:")
        print("  1. Submit a job: python example_usage.py")
        print("  2. View API docs: http://localhost:8000/docs")
        print("  3. View MLflow UI: http://localhost:5000")
        return 0
    else:
        print("⚠️  Some services are not healthy")
        print("=" * 80)
        print()
        print("Troubleshooting:")
        print("  1. Check if services are running: docker-compose ps")
        print("  2. View logs: docker-compose logs -f")
        print("  3. Restart services: docker-compose restart")
        print("  4. Rebuild from scratch: docker-compose down && docker-compose up --build")
        return 1


if __name__ == "__main__":
    sys.exit(main())
