import os
import logging
import pandas as pd
import numpy as np
import mlflow
import mlflow.sklearn
from pathlib import Path
from datetime import datetime
import warnings
warnings.filterwarnings('ignore')

from flaml import AutoML
from data_profiler import DataProfiler
from reporting import ReportGenerator
from deployment_packager import DeploymentPackager

logger = logging.getLogger(__name__)


class AutoMLPipeline:
    """
    Main AutoML pipeline orchestrator.
    Coordinates data profiling, model training, experiment tracking, and reporting.
    """
    
    def __init__(self, job_id, output_dir, mlflow_tracking_uri):
        """
        Initialize the AutoML pipeline.
        
        Args:
            job_id: Unique job identifier
            output_dir: Directory to save all outputs
            mlflow_tracking_uri: URI for MLflow tracking server
        """
        self.job_id = job_id
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        
        # Configure MLflow
        mlflow.set_tracking_uri(mlflow_tracking_uri)
        self.experiment_name = f"automl-job-{job_id}"
        mlflow.set_experiment(self.experiment_name)
        
        logger.info(f"Initialized AutoML pipeline for job {job_id}")
        logger.info(f"Output directory: {output_dir}")
        logger.info(f"MLflow experiment: {self.experiment_name}")
    
    def run(self, data_path, target_column, task_type, time_budget_seconds):
        """
        Run the complete AutoML pipeline.
        
        Args:
            data_path: Path to the input CSV file
            target_column: Name of the target column
            task_type: 'classification' or 'regression'
            time_budget_seconds: Time budget for AutoML search
        
        Returns:
            dict: Summary of results
        """
        logger.info(f"Starting AutoML pipeline for job {self.job_id}")
        
        # Step 1: Load data
        logger.info("Step 1: Loading data...")
        df = pd.read_csv(data_path)
        logger.info(f"Loaded dataset with shape {df.shape}")
        
        # Validate target column exists
        if target_column not in df.columns:
            raise ValueError(f"Target column '{target_column}' not found in dataset")
        
        # Step 2: Data profiling
        logger.info("Step 2: Generating data profile...")
        profiler = DataProfiler(df, target_column, self.output_dir)
        profiler.generate_profile()
        
        # Step 3: Prepare data for AutoML
        logger.info("Step 3: Preparing data for AutoML...")
        X = df.drop(columns=[target_column])
        y = df[target_column]
        
        logger.info(f"Features shape: {X.shape}")
        logger.info(f"Target shape: {y.shape}")
        
        # Step 4: Run AutoML with MLflow tracking
        logger.info("Step 4: Running AutoML search...")
        best_model, automl_results = self._run_automl(
            X, y, task_type, time_budget_seconds
        )
        
        # Step 5: Generate outputs
        logger.info("Step 5: Generating outputs...")
        results = self._generate_outputs(
            best_model, automl_results, X, y, task_type
        )
        
        # Step 6: Generate final report
        logger.info("Step 6: Generating final report...")
        report_gen = ReportGenerator(self.output_dir, self.job_id)
        report_gen.generate_report(
            best_model_name=results['best_model_name'],
            best_model_score=results['best_model_score'],
            evaluation_metric=results['evaluation_metric']
        )
        
        # Step 7: Create deployment package
        logger.info("Step 7: Creating deployment package...")
        packager = DeploymentPackager(self.output_dir)
        packager.create_package(task_type)
        
        logger.info(f"AutoML pipeline completed for job {self.job_id}")
        return results
    
    def _run_automl(self, X, y, task_type, time_budget_seconds):
        """
        Run FLAML AutoML with MLflow tracking.
        
        Args:
            X: Feature data
            y: Target data
            task_type: 'classification' or 'regression'
            time_budget_seconds: Time budget
        
        Returns:
            tuple: (best_model, automl_results)
        """
        # Initialize FLAML AutoML
        automl = AutoML()
        
        # Configure settings based on task type
        if task_type == 'classification':
            # Check if binary or multiclass
            n_classes = len(np.unique(y))
            if n_classes == 2:
                metric = 'f1'
                task = 'classification'
            else:
                metric = 'f1_macro'
                task = 'classification'
        else:
            metric = 'r2'
            task = 'regression'
        
        # Specify estimators to include multiple model families
        # Including linear models, tree-based models, and SVM
        if task_type == 'classification':
            estimator_list = [
                'lgbm', 'xgboost', 'catboost',  # Tree-based
                'rf', 'extra_tree',              # Random forests
                'lrl1', 'lrl2',                  # Linear models (Logistic Regression)
            ]
        else:
            estimator_list = [
                'lgbm', 'xgboost', 'catboost',  # Tree-based
                'rf', 'extra_tree',              # Random forests  
                'xgb_limitdepth',
            ]
        
        # Start MLflow run for the entire AutoML search
        with mlflow.start_run(run_name=f"automl-search-{self.job_id}") as run:
            mlflow.set_tag("job_id", self.job_id)
            mlflow.set_tag("task_type", task_type)
            mlflow.log_param("time_budget_seconds", time_budget_seconds)
            mlflow.log_param("metric", metric)
            mlflow.log_param("n_samples", len(X))
            mlflow.log_param("n_features", X.shape[1])
            
            # Fit AutoML
            logger.info(f"Starting FLAML AutoML with time budget {time_budget_seconds}s")
            automl.fit(
                X, y,
                task=task,
                time_budget=time_budget_seconds,
                metric=metric,
                estimator_list=estimator_list,
                ensemble=True,  # Enable ensemble methods
                log_file_name=str(self.output_dir / "flaml.log"),
                verbose=1
            )
            
            # Log best model information
            best_estimator = automl.best_estimator
            best_config = automl.best_config
            best_loss = automl.best_loss
            
            mlflow.log_param("best_estimator", best_estimator)
            mlflow.log_params({f"best_config_{k}": v for k, v in best_config.items()})
            mlflow.log_metric(f"best_{metric}", -best_loss if metric != 'r2' else best_loss)
            
            # Log the best model
            mlflow.sklearn.log_model(automl.model, "model")
            
            # Store the MLflow run ID
            self.mlflow_run_id = run.info.run_id
            logger.info(f"MLflow run ID: {self.mlflow_run_id}")
        
        # Extract results for leaderboard
        # FLAML stores history in best_config_per_estimator and config_history
        automl_results = {
            'config_history': automl.config_history,
            'best_config_per_estimator': automl.best_config_per_estimator,
            'best_loss_per_estimator': automl.best_loss_per_estimator,
            'best_estimator': best_estimator,
            'best_config': best_config,
            'best_loss': best_loss,
            'metric': metric,
            'model': automl.model
        }
        
        return automl, automl_results
    
    def _generate_outputs(self, automl, automl_results, X, y, task_type):
        """
        Generate all required output artifacts.
        
        Args:
            automl: Trained FLAML AutoML object
            automl_results: Dictionary with AutoML results
            X: Feature data
            y: Target data
            task_type: 'classification' or 'regression'
        
        Returns:
            dict: Results summary
        """
        import pickle
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        import shap
        from sklearn.inspection import permutation_importance
        
        # Save best model
        logger.info("Saving best model...")
        model_path = self.output_dir / "best_model.pkl"
        with open(model_path, "wb") as f:
            pickle.dump(automl.model, f)
        logger.info(f"Saved best model to {model_path}")
        
        # Generate leaderboard
        logger.info("Generating leaderboard...")
        leaderboard_data = []
        
        # Get metric
        metric = automl_results['metric']
        
        # First, add best models from each estimator family
        best_loss_per_estimator = automl_results.get('best_loss_per_estimator', {})
        best_config_per_estimator = automl_results.get('best_config_per_estimator', {})
        
        for estimator_name, best_loss in best_loss_per_estimator.items():
            if metric == 'r2':
                score = best_loss
            else:
                score = -best_loss
            
            leaderboard_data.append({
                'model_id': f"best_{estimator_name}",
                'model_type': estimator_name,
                'mean_cv_score': score,
                'metric': metric
            })
        
        # If config_history is available, parse additional models
        config_hist = automl_results.get('config_history', {})
        for estimator_name, configs in config_hist.items():
            if isinstance(configs, list):
                for idx, config_entry in enumerate(configs):
                    if isinstance(config_entry, dict):
                        val_loss = config_entry.get('val_loss', float('inf'))
                        if val_loss != float('inf'):
                            if metric == 'r2':
                                score = val_loss
                            else:
                                score = -val_loss
                            
                            leaderboard_data.append({
                                'model_id': f"{estimator_name}_{idx}",
                                'model_type': estimator_name,
                                'mean_cv_score': score,
                                'metric': metric
                            })
        
        # Ensure we have the overall best model
        leaderboard_data.append({
            'model_id': 'overall_best',
            'model_type': automl_results['best_estimator'],
            'mean_cv_score': -automl_results['best_loss'] if metric != 'r2' else automl_results['best_loss'],
            'metric': metric
        })
        
        # Create DataFrame and sort by score
        if leaderboard_data:
            leaderboard_df = pd.DataFrame(leaderboard_data)
            leaderboard_df = leaderboard_df.drop_duplicates(subset=['model_id'])
            leaderboard_df = leaderboard_df.sort_values('mean_cv_score', ascending=False)
        else:
            # Fallback: Create minimal leaderboard
            logger.warning("No detailed leaderboard data available, creating minimal leaderboard")
            leaderboard_df = pd.DataFrame([{
                'model_id': 'best_model',
                'model_type': automl_results['best_estimator'],
                'mean_cv_score': -automl_results['best_loss'] if metric != 'r2' else automl_results['best_loss'],
                'metric': metric
            }])
        
        leaderboard_path = self.output_dir / "leaderboard.csv"
        leaderboard_df.to_csv(leaderboard_path, index=False)
        logger.info(f"Saved leaderboard with {len(leaderboard_df)} models to {leaderboard_path}")
        
        # Generate feature importance plot
        logger.info("Generating feature importance plot...")
        try:
            model = automl.model
            
            # Try to get feature importance from the model
            if hasattr(model, 'feature_importances_'):
                importances = model.feature_importances_
                feature_names = X.columns
            else:
                # Use permutation importance as fallback
                result = permutation_importance(model, X, y, n_repeats=10, random_state=42)
                importances = result.importances_mean
                feature_names = X.columns
            
            # Create plot
            indices = np.argsort(importances)[-20:]  # Top 20 features
            plt.figure(figsize=(10, 8))
            plt.barh(range(len(indices)), importances[indices])
            plt.yticks(range(len(indices)), [feature_names[i] for i in indices])
            plt.xlabel('Feature Importance')
            plt.title('Top 20 Feature Importances')
            plt.tight_layout()
            
            importance_path = self.output_dir / "feature_importance.png"
            plt.savefig(importance_path, dpi=100, bbox_inches='tight')
            plt.close()
            logger.info(f"Saved feature importance plot to {importance_path}")
        except Exception as e:
            logger.warning(f"Failed to generate feature importance plot: {e}")
        
        # Generate SHAP summary plot
        logger.info("Generating SHAP summary plot...")
        try:
            # Sample data if too large
            X_sample = X.sample(min(100, len(X)), random_state=42)
            
            # Create SHAP explainer
            explainer = shap.Explainer(automl.model, X_sample)
            shap_values = explainer(X_sample)
            
            # Create summary plot
            plt.figure(figsize=(10, 8))
            shap.summary_plot(shap_values, X_sample, show=False)
            
            shap_path = self.output_dir / "shap_summary.png"
            plt.savefig(shap_path, dpi=100, bbox_inches='tight')
            plt.close()
            logger.info(f"Saved SHAP summary plot to {shap_path}")
        except Exception as e:
            logger.warning(f"Failed to generate SHAP plot: {e}")
            # Create a placeholder plot
            plt.figure(figsize=(10, 8))
            plt.text(0.5, 0.5, f"SHAP plot generation failed:\n{str(e)}", 
                    ha='center', va='center', wrap=True)
            plt.axis('off')
            shap_path = self.output_dir / "shap_summary.png"
            plt.savefig(shap_path, dpi=100, bbox_inches='tight')
            plt.close()
        
        # Save results summary
        logger.info("Saving results summary...")
        best_score = -automl_results['best_loss'] if automl_results['metric'] != 'r2' else automl_results['best_loss']
        
        results = {
            'job_id': self.job_id,
            'best_model_name': automl_results['best_estimator'],
            'best_model_score': float(best_score),
            'evaluation_metric': automl_results['metric'],
            'mlflow_run_id': self.mlflow_run_id
        }
        
        results_file = self.output_dir / "results.txt"
        with open(results_file, "w") as f:
            for key, value in results.items():
                f.write(f"{key}: {value}\n")
        
        return results
