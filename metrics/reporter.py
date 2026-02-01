"""
Automated Report Generator for RL Trading Metrics

Creates comprehensive HTML reports with:
- Executive summary
- Key metrics table
- All visualizations
- Comparison with benchmark
- RL training analysis
"""

import numpy as np
import pandas as pd
from pathlib import Path
from typing import Optional, Dict
from datetime import datetime

from metrics.calculator import MetricsCalculator, MetricsReport
from metrics.visualizer import MetricsVisualizer


class ReportGenerator:
    """Generate comprehensive HTML reports."""
    
    def __init__(self):
        self.calculator = MetricsCalculator()
        self.visualizer = MetricsVisualizer()
    
    def generate_html_report(
        self,
        portfolio_values: np.ndarray,
        returns: Optional[np.ndarray] = None,
        benchmark_values: Optional[np.ndarray] = None,
        dates: Optional[pd.DatetimeIndex] = None,
        episode_rewards: Optional[list] = None,
        experiment_name: str = "Trading Experiment",
        output_dir: str = "./reports"
    ) -> str:
        """
        Generate complete HTML report.
        
        Returns: Path to generated report
        """
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        
        # Calculate metrics
        metrics = self.calculator.calculate_all(
            portfolio_values=portfolio_values,
            returns=returns,
            episode_rewards=episode_rewards
        )
        
        # Generate plots
        plots_dir = output_dir / "plots"
        plots_dir.mkdir(exist_ok=True)
        
        self.visualizer.create_dashboard(
            portfolio_values=portfolio_values,
            returns=returns if returns is not None else np.diff(portfolio_values) / portfolio_values[:-1],
            benchmark_values=benchmark_values,
            dates=dates,
            save_dir=str(plots_dir)
        )
        
        # Generate HTML
        html_content = self._build_html(
            metrics=metrics,
            experiment_name=experiment_name,
            plots_dir=plots_dir,
            has_benchmark=benchmark_values is not None,
            has_rl_metrics=episode_rewards is not None
        )
        
        # Save report
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        report_path = output_dir / f"report_{timestamp}.html"
        
        with open(report_path, 'w') as f:
            f.write(html_content)
        
        print(f"✅ Report generated: {report_path}")
        
        return str(report_path)
    
    def _build_html(
        self,
        metrics: MetricsReport,
        experiment_name: str,
        plots_dir: Path,
        has_benchmark: bool,
        has_rl_metrics: bool
    ) -> str:
        """Build HTML content."""
        
        html = f"""
<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>{experiment_name} - Trading Report</title>
    <style>
        {self._get_css()}
    </style>
</head>
<body>
    <div class="container">
        {self._header_section(experiment_name)}
        {self._executive_summary(metrics)}
        {self._metrics_table(metrics)}
        {self._plots_section(plots_dir, has_rl_metrics)}
        {self._footer_section()}
    </div>
</body>
</html>
        """
        
        return html
    
    def _get_css(self) -> str:
        """Get CSS styles."""
        return """
        body {
            font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif;
            background-color: #f5f5f5;
            margin: 0;
            padding: 20px;
        }
        .container {
            max-width: 1200px;
            margin: 0 auto;
            background-color: white;
            padding: 40px;
            box-shadow: 0 0 10px rgba(0,0,0,0.1);
        }
        h1 {
            color: #2c3e50;
            border-bottom: 3px solid #3498db;
            padding-bottom: 10px;
        }
        h2 {
            color: #34495e;
            margin-top: 40px;
            border-left: 4px solid #3498db;
            padding-left: 15px;
        }
        .summary-box {
            background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
            color: white;
            padding: 30px;
            border-radius: 10px;
            margin: 20px 0;
        }
        .summary-box h3 {
            margin-top: 0;
            font-size: 24px;
        }
        .metric-grid {
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(200px, 1fr));
            gap: 15px;
            margin: 20px 0;
        }
        .metric-card {
            background-color: #ecf0f1;
            padding: 20px;
            border-radius: 5px;
            text-align: center;
        }
        .metric-card .label {
            font-size: 12px;
            color: #7f8c8d;
            text-transform: uppercase;
        }
        .metric-card .value {
            font-size: 28px;
            font-weight: bold;
            color: #2c3e50;
            margin-top: 5px;
        }
        .metric-card.positive .value {
            color: #27ae60;
        }
        .metric-card.negative .value {
            color: #e74c3c;
        }
        table {
            width: 100%;
            border-collapse: collapse;
            margin: 20px 0;
        }
        th, td {
            padding: 12px;
            text-align: left;
            border-bottom: 1px solid #ddd;
        }
        th {
            background-color: #3498db;
            color: white;
        }
        tr:hover {
            background-color: #f5f5f5;
        }
        .plot {
            margin: 30px 0;
            text-align: center;
        }
        .plot img {
            max-width: 100%;
            border: 1px solid #ddd;
            border-radius: 5px;
        }
        .footer {
            margin-top: 50px;
            padding-top: 20px;
            border-top: 1px solid #ddd;
            text-align: center;
            color: #7f8c8d;
            font-size: 12px;
        }
        """
    
    def _header_section(self, experiment_name: str) -> str:
        """Generate header section."""
        timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        return f"""
        <h1>{experiment_name}</h1>
        <p style="color: #7f8c8d;">Generated: {timestamp}</p>
        """
    
    def _executive_summary(self, metrics: MetricsReport) -> str:
        """Generate executive summary."""
        return f"""
        <div class="summary-box">
            <h3>Executive Summary</h3>
            <div class="metric-grid">
                <div class="metric-card {'positive' if metrics.total_return > 0 else 'negative'}">
                    <div class="label">Total Return</div>
                    <div class="value">{metrics.total_return*100:+.2f}%</div>
                </div>
                <div class="metric-card">
                    <div class="label">Sharpe Ratio</div>
                    <div class="value">{metrics.sharpe_ratio:.2f}</div>
                </div>
                <div class="metric-card negative">
                    <div class="label">Max Drawdown</div>
                    <div class="value">{metrics.max_drawdown*100:.2f}%</div>
                </div>
                <div class="metric-card">
                    <div class="label">Win Rate</div>
                    <div class="value">{metrics.win_rate*100:.1f}%</div>
                </div>
            </div>
        </div>
        """
    
    def _metrics_table(self, metrics: MetricsReport) -> str:
        """Generate metrics table."""
        metrics_dict = metrics.to_dict()
        
        html = """
        <h2>Detailed Metrics</h2>
        <table>
            <thead>
                <tr>
                    <th>Metric</th>
                    <th>Value</th>
                    <th>Category</th>
                </tr>
            </thead>
            <tbody>
        """
        
        # Performance metrics
        performance = [
            ('Total Return', metrics.total_return, '%'),
            ('Annualized Return', metrics.annualized_return, '%'),
            ('Sharpe Ratio', metrics.sharpe_ratio, ''),
            ('Sortino Ratio', metrics.sortino_ratio, ''),
            ('Calmar Ratio', metrics.calmar_ratio, ''),
            ('Omega Ratio', metrics.omega_ratio, ''),
        ]
        
        for name, value, unit in performance:
            formatted = f"{value*100:.2f}{unit}" if unit == '%' else f"{value:.3f}"
            html += f"""
                <tr>
                    <td>{name}</td>
                    <td>{formatted}</td>
                    <td>Performance</td>
                </tr>
            """
        
        # Risk metrics
        risk = [
            ('Annualized Volatility', metrics.annualized_volatility, '%'),
            ('Max Drawdown', metrics.max_drawdown, '%'),
            ('Drawdown Duration', metrics.drawdown_duration, ' days'),
            ('VaR (95%)', metrics.value_at_risk_95, '%'),
            ('CVaR (95%)', metrics.conditional_var_95, '%'),
            ('Downside Deviation', metrics.downside_deviation, '%'),
            ('Tail Ratio', metrics.tail_ratio, ''),
        ]
        
        for name, value, unit in risk:
            if unit == '%':
                formatted = f"{value*100:.2f}%"
            elif unit == ' days':
                formatted = f"{value:.0f} days"
            else:
                formatted = f"{value:.3f}"
            html += f"""
                <tr>
                    <td>{name}</td>
                    <td>{formatted}</td>
                    <td>Risk</td>
                </tr>
            """
        
        # Stability metrics
        stability = [
            ('Win Rate', metrics.win_rate, '%'),
            ('Profit Factor', metrics.profit_factor, ''),
            ('Stability (R²)', metrics.stability, ''),
            ('Recovery Factor', metrics.recovery_factor, ''),
            ('Ulcer Index', metrics.ulcer_index, ''),
        ]
        
        for name, value, unit in stability:
            formatted = f"{value*100:.2f}{unit}" if unit == '%' else f"{value:.3f}"
            html += f"""
                <tr>
                    <td>{name}</td>
                    <td>{formatted}</td>
                    <td>Stability</td>
                </tr>
            """
        
        html += """
            </tbody>
        </table>
        """
        
        return html
    
    def _plots_section(self, plots_dir: Path, has_rl_metrics: bool) -> str:
        """Generate plots section."""
        html = "<h2>Visualizations</h2>"
        
        plot_files = [
            ('equity_curve.png', 'Equity Curve'),
            ('drawdown.png', 'Drawdown Analysis'),
            ('returns_distribution.png', 'Returns Distribution'),
            ('rolling_metrics.png', 'Rolling Metrics'),
            ('monthly_heatmap.png', 'Monthly Returns Heatmap'),
        ]
        
        for filename, title in plot_files:
            plot_path = plots_dir / filename
            if plot_path.exists():
                html += f"""
                <div class="plot">
                    <h3>{title}</h3>
                    <img src="plots/{filename}" alt="{title}">
                </div>
                """
        
        return html
    
    def _footer_section(self) -> str:
        """Generate footer."""
        return """
        <div class="footer">
            Generated by RL Trading Metrics System
        </div>
        """


# ============================================================================
# Example Usage
# ============================================================================

if __name__ == "__main__":
    # Simulate trading results
    np.random.seed(42)
    n_days = 252 * 2  # 2 years
    
    daily_returns = np.random.randn(n_days) * 0.01 + 0.0005
    portfolio_values = 100000 * np.cumprod(1 + daily_returns)
    dates = pd.date_range('2022-01-01', periods=n_days, freq='D')
    
    # Generate report
    generator = ReportGenerator()
    
    report_path = generator.generate_html_report(
        portfolio_values=portfolio_values,
        returns=daily_returns,
        dates=dates,
        experiment_name="Baseline PPO Trading Agent",
        output_dir="./reports"
    )
    
    print(f"\n✅ Report saved to: {report_path}")
    print(f"   Open in browser to view!")
