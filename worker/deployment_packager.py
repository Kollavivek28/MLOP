import logging
import shutil
from pathlib import Path

logger = logging.getLogger(__name__)


class DeploymentPackager:
    """
    Creates a self-contained deployment package for the best model.
    """
    
    def __init__(self, output_dir):
        """
        Initialize the deployment packager.
        
        Args:
            output_dir: Directory containing the best model
        """
        self.output_dir = Path(output_dir)
        self.deployment_dir = self.output_dir / "deployment"
    
    def create_package(self, task_type):
        """
        Create a complete deployment package.
        
        Args:
            task_type: 'classification' or 'regression'
        
        Returns:
            Path: Path to the deployment directory
        """
        logger.info("Creating deployment package...")
        
        # Create deployment directory
        self.deployment_dir.mkdir(parents=True, exist_ok=True)
        
        # Copy model file
        source_model = self.output_dir / "best_model.pkl"
        target_model = self.deployment_dir / "model.pkl"
        
        if source_model.exists():
            shutil.copy(source_model, target_model)
            logger.info(f"Copied model to {target_model}")
        else:
            logger.error("Best model file not found!")
            raise FileNotFoundError("best_model.pkl not found")
        
        # Create main.py
        self._create_main_py(task_type)
        
        # Create requirements.txt
        self._create_requirements()
        
        # Create Dockerfile
        self._create_dockerfile()
        
        logger.info(f"Deployment package created at {self.deployment_dir}")
        return self.deployment_dir
    
    def _create_main_py(self, task_type):
        """Create the FastAPI application for model serving."""
        
        main_py_content = '''import pickle
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from typing import List, Dict, Any
import logging

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Initialize FastAPI
app = FastAPI(title="AutoML Model Prediction Service", version="1.0.0")

# Load the model
try:
    with open("model.pkl", "rb") as f:
        model = pickle.load(f)
    logger.info("Model loaded successfully")
except Exception as e:
    logger.error(f"Failed to load model: {e}")
    raise


class PredictionRequest(BaseModel):
    """Request model for predictions."""
    data: List[Dict[str, Any]]


class PredictionResponse(BaseModel):
    """Response model for predictions."""
    predictions: List[Any]


@app.get("/")
async def root():
    """Root endpoint."""
    return {"message": "AutoML Model Prediction Service", "status": "running"}


@app.get("/health")
async def health_check():
    """Health check endpoint."""
    return {"status": "healthy"}


@app.post("/predict", response_model=PredictionResponse)
async def predict(request: PredictionRequest):
    """
    Make predictions using the loaded model.
    
    Args:
        request: PredictionRequest with data field containing list of feature dicts
    
    Returns:
        PredictionResponse with predictions list
    """
    try:
        # Convert input data to DataFrame
        df = pd.DataFrame(request.data)
        logger.info(f"Received prediction request with {len(df)} samples")
        
        # Make predictions
        predictions = model.predict(df)
        
        # Convert predictions to list
        predictions_list = predictions.tolist()
        
        logger.info(f"Generated {len(predictions_list)} predictions")
        
        return PredictionResponse(predictions=predictions_list)
    
    except Exception as e:
        logger.error(f"Prediction failed: {e}")
        raise HTTPException(status_code=500, detail=f"Prediction failed: {str(e)}")


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8080)
'''
        
        main_py_path = self.deployment_dir / "main.py"
        with open(main_py_path, "w") as f:
            f.write(main_py_content)
        
        logger.info(f"Created main.py at {main_py_path}")
    
    def _create_requirements(self):
        """Create requirements.txt for the deployment service."""
        
        requirements_content = """fastapi==0.109.0
uvicorn[standard]==0.27.0
pandas==2.1.4
scikit-learn==1.4.0
xgboost==2.0.3
lightgbm==4.2.0
catboost==1.2.2
numpy==1.26.3
pydantic==2.5.3
"""
        
        requirements_path = self.deployment_dir / "requirements.txt"
        with open(requirements_path, "w") as f:
            f.write(requirements_content)
        
        logger.info(f"Created requirements.txt at {requirements_path}")
    
    def _create_dockerfile(self):
        """Create Dockerfile for the deployment service."""
        
        dockerfile_content = """FROM python:3.10-slim

WORKDIR /app

# Install dependencies
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy application files
COPY model.pkl .
COPY main.py .

# Expose port
EXPOSE 8080

# Run the application
CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8080"]
"""
        
        dockerfile_path = self.deployment_dir / "Dockerfile"
        with open(dockerfile_path, "w") as f:
            f.write(dockerfile_content)
        
        logger.info(f"Created Dockerfile at {dockerfile_path}")
