import os
import uuid
from datetime import datetime
from fastapi import FastAPI, File, UploadFile, Form, HTTPException
from fastapi.responses import JSONResponse
from celery import Celery
from celery.result import AsyncResult
import logging
from pathlib import Path

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Environment variables
CELERY_BROKER_URL = os.getenv("CELERY_BROKER_URL", "redis://redis:6379/0")
CELERY_RESULT_BACKEND = os.getenv("CELERY_RESULT_BACKEND", "redis://redis:6379/0")
OUTPUT_DIR = os.getenv("OUTPUT_DIR", "/app/output")

# Initialize FastAPI
app = FastAPI(title="AutoML System API", version="1.0.0")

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
)


@app.get("/health")
async def health_check():
    """Health check endpoint for Docker healthcheck."""
    return {"status": "healthy"}


@app.post("/jobs")
async def create_job(
    file: UploadFile = File(...),
    target_column: str = Form(...),
    task_type: str = Form(...),
    time_budget_seconds: int = Form(...)
):
    """
    Submit a new AutoML job.
    
    Args:
        file: CSV dataset file
        target_column: Name of the target variable column
        task_type: Either 'classification' or 'regression'
        time_budget_seconds: Maximum time for AutoML search
    
    Returns:
        JSON with job_id and status
    """
    # Validate inputs
    if task_type not in ['classification', 'regression']:
        raise HTTPException(
            status_code=400,
            detail="task_type must be 'classification' or 'regression'"
        )
    
    if time_budget_seconds < 10:
        raise HTTPException(
            status_code=400,
            detail="time_budget_seconds must be at least 10"
        )
    
    if not file.filename.endswith('.csv'):
        raise HTTPException(
            status_code=400,
            detail="File must be a CSV file"
        )
    
    # Generate unique job ID
    job_id = str(uuid.uuid4())
    
    # Create output directory for this job
    job_output_dir = Path(OUTPUT_DIR) / job_id
    job_output_dir.mkdir(parents=True, exist_ok=True)
    
    # Save uploaded file
    file_path = job_output_dir / "input_data.csv"
    try:
        contents = await file.read()
        with open(file_path, "wb") as f:
            f.write(contents)
        logger.info(f"Saved uploaded file to {file_path}")
    except Exception as e:
        logger.error(f"Failed to save uploaded file: {e}")
        raise HTTPException(status_code=500, detail="Failed to save uploaded file")
    
    # Submit task to Celery worker
    try:
        task = celery_app.send_task(
            'tasks.run_automl_pipeline',
            args=[
                job_id,
                str(file_path),
                target_column,
                task_type,
                time_budget_seconds
            ]
        )
        logger.info(f"Submitted job {job_id} with task ID {task.id}")
        
        # Save task ID for later retrieval
        task_id_file = job_output_dir / "task_id.txt"
        with open(task_id_file, "w") as f:
            f.write(task.id)
        
    except Exception as e:
        logger.error(f"Failed to submit task: {e}")
        raise HTTPException(status_code=500, detail="Failed to submit job to worker")
    
    return JSONResponse(
        status_code=202,
        content={
            "job_id": job_id,
            "status": "PENDING"
        }
    )


@app.get("/jobs/{job_id}")
async def get_job_status(job_id: str):
    """
    Get the status of a submitted job.
    
    Args:
        job_id: The job ID
    
    Returns:
        JSON with job status and timing information
    """
    # Check if job directory exists
    job_output_dir = Path(OUTPUT_DIR) / job_id
    if not job_output_dir.exists():
        raise HTTPException(status_code=404, detail="Job not found")
    
    # Get task result
    # We need to retrieve the task ID associated with this job
    # For simplicity, we'll look for a task_id.txt file
    task_id_file = job_output_dir / "task_id.txt"
    
    if task_id_file.exists():
        with open(task_id_file, "r") as f:
            task_id = f.read().strip()
        
        task_result = AsyncResult(task_id, app=celery_app)
        status = task_result.state
        
        # Get timing information from metadata file if it exists
        metadata_file = job_output_dir / "metadata.txt"
        start_time = None
        end_time = None
        
        if metadata_file.exists():
            with open(metadata_file, "r") as f:
                lines = f.readlines()
                for line in lines:
                    if line.startswith("start_time:"):
                        start_time = line.split(":", 1)[1].strip()
                    elif line.startswith("end_time:"):
                        end_time = line.split(":", 1)[1].strip()
        
        return {
            "job_id": job_id,
            "status": status,
            "start_time": start_time,
            "end_time": end_time
        }
    else:
        # Job was just created but task_id not yet written
        return {
            "job_id": job_id,
            "status": "PENDING",
            "start_time": None,
            "end_time": None
        }


@app.get("/jobs/{job_id}/results")
async def get_job_results(job_id: str):
    """
    Get the results of a completed job.
    
    Args:
        job_id: The job ID
    
    Returns:
        JSON with best model information and MLflow run ID
    """
    # Check if job directory exists
    job_output_dir = Path(OUTPUT_DIR) / job_id
    if not job_output_dir.exists():
        raise HTTPException(status_code=404, detail="Job not found")
    
    # Check if results file exists
    results_file = job_output_dir / "results.txt"
    if not results_file.exists():
        raise HTTPException(status_code=404, detail="Results not yet available")
    
    # Read results
    try:
        results = {}
        with open(results_file, "r") as f:
            lines = f.readlines()
            for line in lines:
                if ":" in line:
                    key, value = line.split(":", 1)
                    key = key.strip()
                    value = value.strip()
                    
                    # Convert to appropriate type
                    if key == "best_model_score":
                        value = float(value)
                    
                    results[key] = value
        
        # Ensure all required fields are present
        required_fields = ["job_id", "best_model_name", "best_model_score", 
                          "evaluation_metric", "mlflow_run_id"]
        for field in required_fields:
            if field not in results:
                raise HTTPException(
                    status_code=500,
                    detail=f"Results file is missing required field: {field}"
                )
        
        return results
    
    except Exception as e:
        logger.error(f"Failed to read results: {e}")
        raise HTTPException(status_code=500, detail="Failed to read results")


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
