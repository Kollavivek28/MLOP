import logging
from pathlib import Path
import pandas as pd

logger = logging.getLogger(__name__)


class ReportGenerator:
    """
    Generates comprehensive HTML reports for AutoML results.
    """
    
    def __init__(self, output_dir, job_id):
        """
        Initialize the report generator.
        
        Args:
            output_dir: Directory containing all the artifacts
            job_id: Unique job identifier
        """
        self.output_dir = Path(output_dir)
        self.job_id = job_id
    
    def generate_report(self, best_model_name, best_model_score, evaluation_metric):
        """
        Generate a comprehensive HTML summary report.
        
        Args:
            best_model_name: Name of the best model
            best_model_score: Score of the best model
            evaluation_metric: Metric used for evaluation
        
        Returns:
            Path: Path to the generated report
        """
        logger.info("Generating summary report...")
        
        html = self._create_html_report(
            best_model_name, best_model_score, evaluation_metric
        )
        
        report_path = self.output_dir / "summary_report.html"
        with open(report_path, "w") as f:
            f.write(html)
        
        logger.info(f"Summary report saved to {report_path}")
        return report_path
    
    def _create_html_report(self, best_model_name, best_model_score, evaluation_metric):
        """
        Create the HTML content for the report.
        
        Returns:
            str: HTML content
        """
        html = """
        <!DOCTYPE html>
        <html>
        <head>
            <title>AutoML Summary Report</title>
            <style>
                body {
                    font-family: Arial, sans-serif;
                    margin: 40px;
                    background-color: #f5f5f5;
                }
                .container {
                    max-width: 1200px;
                    margin: 0 auto;
                    background-color: white;
                    padding: 30px;
                    box-shadow: 0 0 10px rgba(0,0,0,0.1);
                }
                h1 {
                    color: #2c3e50;
                    border-bottom: 3px solid #3498db;
                    padding-bottom: 10px;
                }
                h2 {
                    color: #34495e;
                    margin-top: 30px;
                    border-bottom: 2px solid #ecf0f1;
                    padding-bottom: 5px;
                }
                table {
                    border-collapse: collapse;
                    width: 100%;
                    margin: 20px 0;
                }
                th, td {
                    border: 1px solid #ddd;
                    padding: 12px;
                    text-align: left;
                }
                th {
                    background-color: #3498db;
                    color: white;
                }
                tr:nth-child(even) {
                    background-color: #f2f2f2;
                }
                .metric-box {
                    background-color: #3498db;
                    color: white;
                    padding: 20px;
                    border-radius: 5px;
                    margin: 20px 0;
                }
                .metric-value {
                    font-size: 36px;
                    font-weight: bold;
                }
                img {
                    max-width: 100%;
                    height: auto;
                    margin: 20px 0;
                    border: 1px solid #ddd;
                }
            </style>
        </head>
        <body>
            <div class="container">
        """
        
        html += f"<h1>AutoML Summary Report</h1>"
        html += f"<p><strong>Job ID:</strong> {self.job_id}</p>"
        
        # Data Summary Section
        html += "<h2>1. Data Summary</h2>"
        html += "<p>The data profile report provides detailed statistical analysis of the input dataset.</p>"
        html += "<p><a href='data_profile.html' target='_blank'>View Full Data Profile Report</a></p>"
        
        # Best Model Section
        html += "<h2>2. Best Model</h2>"
        html += f"<div class='metric-box'>"
        html += f"<div>Best Model: <strong>{best_model_name}</strong></div>"
        html += f"<div>Evaluation Metric: <strong>{evaluation_metric}</strong></div>"
        html += f"<div class='metric-value'>{best_model_score:.4f}</div>"
        html += f"</div>"
        
        # Leaderboard Section
        html += "<h2>3. Model Leaderboard</h2>"
        html += "<p>Performance comparison of all evaluated models:</p>"
        
        leaderboard_path = self.output_dir / "leaderboard.csv"
        if leaderboard_path.exists():
            try:
                leaderboard_df = pd.read_csv(leaderboard_path)
                html += leaderboard_df.to_html(index=False, classes='dataframe')
            except Exception as e:
                html += f"<p>Error loading leaderboard: {e}</p>"
        else:
            html += "<p>Leaderboard not available</p>"
        
        # Feature Importance Section
        html += "<h2>4. Feature Importance</h2>"
        html += "<p>Top features that contribute most to the model's predictions:</p>"
        
        importance_path = self.output_dir / "feature_importance.png"
        if importance_path.exists():
            html += "<img src='feature_importance.png' alt='Feature Importance Plot'>"
        else:
            html += "<p>Feature importance plot not available</p>"
        
        # Explainability Section
        html += "<h2>5. Model Explainability (SHAP)</h2>"
        html += "<p>SHAP (SHapley Additive exPlanations) values show how each feature impacts predictions:</p>"
        
        shap_path = self.output_dir / "shap_summary.png"
        if shap_path.exists():
            html += "<img src='shap_summary.png' alt='SHAP Summary Plot'>"
        else:
            html += "<p>SHAP summary plot not available</p>"
        
        html += """
            </div>
        </body>
        </html>
        """
        
        return html
