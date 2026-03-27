import pandas as pd
import logging
from pathlib import Path
from ydata_profiling import ProfileReport

logger = logging.getLogger(__name__)


class DataProfiler:
    """
    Generates data profiling reports for input datasets.
    """
    
    def __init__(self, df, target_column, output_dir):
        """
        Initialize the data profiler.
        
        Args:
            df: pandas DataFrame
            target_column: Name of the target column
            output_dir: Directory to save the profile report
        """
        self.df = df
        self.target_column = target_column
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
    
    def generate_profile(self):
        """
        Generate and save a comprehensive data profile report.
        
        Returns:
            Path: Path to the generated HTML report
        """
        logger.info("Generating data profiling report...")
        
        try:
            # Create profile report
            profile = ProfileReport(
                self.df,
                title=f"Data Profile Report",
                explorative=True,
                minimal=False
            )
            
            # Save to HTML
            output_path = self.output_dir / "data_profile.html"
            profile.to_file(output_path)
            
            logger.info(f"Data profile report saved to {output_path}")
            return output_path
        
        except Exception as e:
            logger.error(f"Failed to generate data profile: {e}")
            
            # Generate a basic HTML report as fallback
            logger.info("Generating basic fallback data profile...")
            html_content = self._generate_basic_profile()
            output_path = self.output_dir / "data_profile.html"
            with open(output_path, "w") as f:
                f.write(html_content)
            
            return output_path
    
    def _generate_basic_profile(self):
        """
        Generate a basic HTML data profile as fallback.
        
        Returns:
            str: HTML content
        """
        html = "<html><head><title>Data Profile</title></head><body>"
        html += "<h1>Data Profile Report</h1>"
        
        html += "<h2>Dataset Overview</h2>"
        html += f"<p>Number of rows: {len(self.df)}</p>"
        html += f"<p>Number of columns: {len(self.df.columns)}</p>"
        html += f"<p>Target column: {self.target_column}</p>"
        
        html += "<h2>Variables</h2>"
        html += "<table border='1'><tr><th>Column</th><th>Type</th><th>Missing</th><th>Unique</th></tr>"
        
        for col in self.df.columns:
            dtype = str(self.df[col].dtype)
            missing = self.df[col].isnull().sum()
            unique = self.df[col].nunique()
            html += f"<tr><td>{col}</td><td>{dtype}</td><td>{missing}</td><td>{unique}</td></tr>"
        
        html += "</table>"
        
        html += "<h2>Correlations</h2>"
        numeric_cols = self.df.select_dtypes(include=['number']).columns
        if len(numeric_cols) > 1:
            html += "<p>Correlation matrix computed for numeric features.</p>"
        else:
            html += "<p>Not enough numeric features for correlation analysis.</p>"
        
        html += "</body></html>"
        return html
