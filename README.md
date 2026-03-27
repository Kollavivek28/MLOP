# AutoML System

A complete, enterprise-grade Automated Machine Learning (AutoML) system that automates feature engineering, model selection, and hyperparameter tuning for tabular data. The system uses distributed task processing with Celery, experiment tracking with MLflow, and containerized deployment with Docker.

## Features

- **Automated ML Pipeline**: End-to-end automation from data profiling to model deployment
- **Multiple Model Families**: Evaluates tree-based models (XGBoost, LightGBM, CatBoost), random forests, and linear models
- **Ensemble Methods**: Automatically builds and evaluates ensemble models
- **Distributed Processing**: Asynchronous job processing using Celery with Redis
- **Experiment Tracking**: Complete experiment tracking and artifact management with MLflow
- **Explainability**: Generates feature importance and SHAP plots for model interpretability
- **Deployment Ready**: Automatically packages models with Docker containers and FastAPI endpoints
- **Comprehensive Reporting**: Generates detailed HTML reports with data profiles and model analysis

## Architecture

The system consists of four main services orchestrated with Docker Compose:

1. **API Service** (FastAPI): REST API for job submission and status checking
2. **Worker Service** (Celery): Executes AutoML pipelines asynchronously
3. **Redis**: Message broker for Celery task queue
4. **MLflow**: Experiment tracking server with persistent storage

```
┌─────────────┐
│   Client    │
└──────┬──────┘
       │ HTTP
       ▼
┌─────────────┐     ┌─────────────┐
│  API (Fast  │────▶│   Redis     │
│   API)      │     │  (Broker)   │
└─────────────┘     └──────┬──────┘
       │                   │
       │                   ▼
       │            ┌─────────────┐
       │            │   Worker    │
       │            │  (Celery)   │
       │            └──────┬──────┘
       │                   │
       ▼                   ▼
┌─────────────────────────────┐
│   MLflow Tracking Server    │
└─────────────────────────────┘
```

## Prerequisites

- Docker and Docker Compose
- At least 4GB of available RAM
- 10GB of free disk space

## Quick Start

### 1. Clone the Repository

```bash
git clone <repository-url>
cd automl-system
```

### 2. Configure Environment

Copy the example environment file and adjust if needed:

```bash
cp .env.example .env
```

### 3. Start the System

```bash
docker-compose up --build
```

This will start all services. Wait for all health checks to pass (typically 2-3 minutes).

### 4. Access the Services

- **API**: http://localhost:8000
- **MLflow UI**: http://localhost:5000
- **API Documentation**: http://localhost:8000/docs

## Usage

### Submit an AutoML Job

```bash
curl -X POST "http://localhost:8000/jobs" \
  -F "file=@dataset.csv" \
  -F "target_column=target" \
  -F "task_type=classification" \
  -F "time_budget_seconds=300"
```

Response:
```json
{
  "job_id": "550e8400-e29b-41d4-a716-446655440000",
  "status": "PENDING"
}
```

### Check Job Status

```bash
curl "http://localhost:8000/jobs/{job_id}"
```

Response:
```json
{
  "job_id": "550e8400-e29b-41d4-a716-446655440000",
  "status": "SUCCESS",
  "start_time": "2026-03-27T10:00:00Z",
  "end_time": "2026-03-27T10:05:30Z"
}
```

### Get Job Results

```bash
curl "http://localhost:8000/jobs/{job_id}/results"
```

Response:
```json
{
  "job_id": "550e8400-e29b-41d4-a716-446655440000",
  "best_model_name": "lgbm",
  "best_model_score": 0.9542,
  "evaluation_metric": "f1_macro",
  "mlflow_run_id": "a1b2c3d4e5f6g7h8"
}
```

## Output Artifacts

After a job completes, the following artifacts are generated in `output/{job_id}/`:

- **data_profile.html**: Comprehensive data analysis report with statistics and visualizations
- **best_model.pkl**: Serialized best model pipeline (includes preprocessing)
- **leaderboard.csv**: Performance comparison of all evaluated models
- **feature_importance.png**: Bar chart of top feature importances
- **shap_summary.png**: SHAP summary plot for model explainability
- **summary_report.html**: Comprehensive HTML report with all results
- **deployment/**: Self-contained deployment package
  - `model.pkl`: Copy of the best model
  - `main.py`: FastAPI service for predictions
  - `requirements.txt`: Python dependencies
  - `Dockerfile`: Container configuration

## Deployment

To deploy the trained model:

```bash
cd output/{job_id}/deployment
docker build -t automl-model:latest .
docker run -p 8080:8080 automl-model:latest
```

The prediction service will be available at http://localhost:8080

### Making Predictions

```bash
curl -X POST "http://localhost:8080/predict" \
  -H "Content-Type: application/json" \
  -d '{
    "data": [
      {"feature1": 1.0, "feature2": 2.0, "feature3": "value"}
    ]
  }'
```

Response:
```json
{
  "predictions": [0]
}
```

## API Endpoints

### POST /jobs

Submit a new AutoML job.

**Request** (multipart/form-data):
- `file`: CSV dataset file
- `target_column`: Name of the target variable
- `task_type`: Either 'classification' or 'regression'
- `time_budget_seconds`: Maximum time for AutoML search

**Response** (202 Accepted):
```json
{
  "job_id": "string",
  "status": "PENDING"
}
```

### GET /jobs/{job_id}

Check the status of a job.

**Response** (200 OK):
```json
{
  "job_id": "string",
  "status": "PENDING|RUNNING|SUCCESS|FAILED",
  "start_time": "ISO 8601 timestamp or null",
  "end_time": "ISO 8601 timestamp or null"
}
```

### GET /jobs/{job_id}/results

Get the results of a completed job.

**Response** (200 OK):
```json
{
  "job_id": "string",
  "best_model_name": "string",
  "best_model_score": 0.95,
  "evaluation_metric": "string",
  "mlflow_run_id": "string"
}
```

**Response** (404 Not Found): If job is not complete or doesn't exist

## Configuration

All configuration is managed through environment variables documented in `.env.example`:

- `CELERY_BROKER_URL`: Redis URL for Celery broker
- `CELERY_RESULT_BACKEND`: Redis URL for result storage
- `MLFLOW_TRACKING_URI`: MLflow server URI
- `API_PORT`: Port for the API service
- `OUTPUT_DIR`: Directory for job outputs

## AutoML Configuration

The system uses FLAML (Fast Lightweight AutoML) with the following configuration:

- **Model Families**: LightGBM, XGBoost, CatBoost, Random Forest, Extra Trees, Linear Models
- **Ensemble Methods**: Enabled by default (stacking, voting)
- **Optimization**: Bayesian optimization for hyperparameter tuning
- **Feature Engineering**: Automatic handling of missing values, encoding, and scaling

## Monitoring and Debugging

### View Logs

```bash
# All services
docker-compose logs -f

# Specific service
docker-compose logs -f worker
docker-compose logs -f api
```

### MLflow UI

Access the MLflow UI at http://localhost:5000 to view:
- Experiment runs and metrics
- Hyperparameter configurations
- Model artifacts
- Performance comparisons

### Health Checks

Check the health of all services:

```bash
docker-compose ps
```

## Development

### Running Tests

```bash
# Install test dependencies
pip install -r tests/requirements-test.txt

# Run tests
pytest tests/
```

### Project Structure

```
.
├── docker-compose.yml          # Service orchestration
├── .env.example               # Environment variables template
├── api/                       # API service
│   ├── Dockerfile
│   ├── main.py               # FastAPI application
│   └── requirements.txt
├── worker/                    # Celery worker service
│   ├── Dockerfile
│   ├── tasks.py              # Celery task definitions
│   ├── automl_pipeline.py    # Main AutoML orchestration
│   ├── data_profiler.py      # Data profiling logic
│   ├── reporting.py          # Report generation
│   ├── deployment_packager.py # Deployment package creation
│   └── requirements.txt
├── output/                    # Generated outputs (git-ignored)
└── README.md
```

## Troubleshooting

### Services not starting

Check that all required ports are available:
- 8000 (API)
- 5000 (MLflow)
- 6379 (Redis)

### Out of memory errors

Reduce the time budget or use a smaller dataset for testing. For production, increase Docker's memory allocation.

### Worker not processing jobs

Check the worker logs:
```bash
docker-compose logs worker
```

Verify Redis is healthy:
```bash
docker-compose ps redis
```

### MLflow experiments not appearing

Ensure the MLflow service is healthy:
```bash
curl http://localhost:5000/health
```

## Performance Considerations

- **Time Budget**: Start with 60-300 seconds for quick experiments. For production, use 1800-3600 seconds.
- **Dataset Size**: The system handles datasets up to 100MB by default. Adjust `MAX_UPLOAD_SIZE_MB` for larger files.
- **Worker Concurrency**: Adjust `WORKER_CONCURRENCY` in `.env` based on available CPU cores.

## Security Notes

- File uploads are validated for CSV format
- Filenames are sanitized to prevent directory traversal
- Each job is isolated in its own directory
- No authentication is implemented (add for production use)

## License

MIT License

## Support

For issues and questions, please open an issue on the project repository.
