import os
import logging
from celery import Celery
from datetime import datetime
from pathlib import Path

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Environment variables
CELERY_BROKER_URL = os.getenv("CELERY_BROKER_URL", "redis://redis:6379/0")
CELERY_RESULT_BACKEND = os.getenv("CELERY_RESULT_BACKEND", "redis://redis:6379/0")
MLFLOW_TRACKING_URI = os.getenv("MLFLOW_TRACKING_URI", "http://mlflow:5000")
OUTPUT_DIR = os.getenv("OUTPUT_DIR", "/app/output")

# Initialize Celery
celery_app = Celery(
    "automl_tasks",
    broker=CELERY_BROKER_URL,
    backend=CELERY_RESULT_BACKEND
)

celery_app.conf.update(
    task_serializer='json',
    accept_content=['json'],
    result_serializer='json',
    timezone='UTC',
    enable_utc=True,
    task_track_started=True,
)

# Import the actual pipeline logic
from automl_pipeline import AutoMLPipeline


@celery_app.task(name='tasks.run_automl_pipeline', bind=True)
def run_automl_pipeline(self, job_id, file_path, target_column, task_type, time_budget_seconds):
    """
    Main Celery task to run the AutoML pipeline.
    
    Args:
        job_id: Unique job identifier
        file_path: Path to the input CSV file
        target_column: Name of the target column
        task_type: 'classification' or 'regression'
        time_budget_seconds: Time budget for AutoML search
    
    Returns:
        dict: Summary of the results
    """
    logger.info(f"Starting AutoML pipeline for job {job_id}")
    
    # Save task ID
    job_output_dir = Path(OUTPUT_DIR) / job_id
    task_id_file = job_output_dir / "task_id.txt"
    with open(task_id_file, "w") as f:
        f.write(self.request.id)
    
    # Save metadata with start time
    start_time = datetime.utcnow()
    metadata_file = job_output_dir / "metadata.txt"
    with open(metadata_file, "w") as f:
        f.write(f"start_time: {start_time.isoformat()}Z\n")
    
    try:
        # Initialize the AutoML pipeline
        pipeline = AutoMLPipeline(
            job_id=job_id,
            output_dir=str(job_output_dir),
            mlflow_tracking_uri=MLFLOW_TRACKING_URI
        )
        
        # Run the complete pipeline
        results = pipeline.run(
            data_path=file_path,
            target_column=target_column,
            task_type=task_type,
            time_budget_seconds=time_budget_seconds
        )
        
        # Update metadata with end time
        end_time = datetime.utcnow()
        with open(metadata_file, "a") as f:
            f.write(f"end_time: {end_time.isoformat()}Z\n")
            f.write(f"status: SUCCESS\n")
        
        logger.info(f"AutoML pipeline completed successfully for job {job_id}")
        return results
    
    except Exception as e:
        logger.error(f"AutoML pipeline failed for job {job_id}: {e}")
        
        # Update metadata with end time and error
        end_time = datetime.utcnow()
        with open(metadata_file, "a") as f:
            f.write(f"end_time: {end_time.isoformat()}Z\n")
            f.write(f"status: FAILED\n")
            f.write(f"error: {str(e)}\n")
        
        raise
