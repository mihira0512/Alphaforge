"""
Visualization Module for RL Trading Metrics

Plot types:
1. Equity curve
2. Drawdown plot
3. Returns distribution
4. Rolling metrics (Sharpe, vol, DD)
5. Trade analysis
6. RL learning curves
7. Correlation heatmaps
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from typing import Optional, List, Tuple
from pathlib import Path


# Set style
plt.style.use('seaborn-v0_8-darkgrid')
sns.set_palette("husl")


class MetricsVisualizer:
    """Create visualizations for trading metrics."""
    
    def __init__(self, figsize: Tuple[int, int] = (12, 6)):
        self.figsize = figsize
    
    def plot_equity_curve(
        self,
        portfolio_values: np.ndarray,
        benchmark_values: Optional[np.ndarray] = None,
        dates: Optional[pd.DatetimeIndex] = None,
        save_path: Optional[str] = None
    ):
        """
        Plot 1: Equity curve with optional benchmark.
        
        Shows portfolio growth over time.
        """
        fig, ax = plt.subplots(figsize=self.figsize)
        
        x = dates if dates is not None else np.arange(len(portfolio_values))
        
        # Portfolio
        ax.plot(x, portfolio_values, label='Portfolio', linewidth=2)
        
        # Benchmark
        if benchmark_values is not None:
            ax.plot(x, benchmark_values, label='Benchmark', linewidth=2, alpha=0.7)
        
        ax.set_xlabel('Date' if dates is not None else 'Days')
        ax.set_ylabel('Portfolio Value ($)')
        ax.set_title('Equity Curve', fontsize=14, fontweight='bold')
        ax.legend()
        ax.grid(True, alpha=0.3)
        
        # Format y-axis as currency
        ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda x, p: f'${x:,.0f}'))
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        
        return fig
    
    def plot_drawdown(
        self,
        portfolio_values: np.ndarray,
        dates: Optional[pd.DatetimeIndex] = None,
        save_path: Optional[str] = None
    ):
        """
        Plot 2: Drawdown over time.
        
        Shows portfolio declines from peak.
        """
        # Compute drawdown
        cummax = np.maximum.accumulate(portfolio_values)
        drawdown = (portfolio_values - cummax) / cummax * 100  # As percentage
        
        fig, ax = plt.subplots(figsize=self.figsize)
        
        x = dates if dates is not None else np.arange(len(drawdown))
        
        ax.fill_between(x, 0, drawdown, alpha=0.3, color='red')
        ax.plot(x, drawdown, color='darkred', linewidth=1.5)
        
        ax.set_xlabel('Date' if dates is not None else 'Days')
        ax.set_ylabel('Drawdown (%)')
        ax.set_title('Drawdown Over Time', fontsize=14, fontweight='bold')
        ax.grid(True, alpha=0.3)
        
        # Highlight max drawdown
        max_dd_idx = np.argmin(drawdown)
        max_dd = drawdown[max_dd_idx]
        ax.axhline(max_dd, color='red', linestyle='--', alpha=0.5, label=f'Max DD: {max_dd:.2f}%')
        ax.legend()
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        
        return fig
    
    def plot_returns_distribution(
        self,
        returns: np.ndarray,
        save_path: Optional[str] = None
    ):
        """
        Plot 3: Returns distribution histogram.
        
        Shows distribution of daily returns.
        """
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
        
        # Histogram
        ax1.hist(returns * 100, bins=50, alpha=0.7, edgecolor='black')
        ax1.axvline(0, color='red', linestyle='--', linewidth=2)
        ax1.axvline(np.mean(returns) * 100, color='green', linestyle='--', 
                   linewidth=2, label=f'Mean: {np.mean(returns)*100:.3f}%')
        ax1.set_xlabel('Daily Return (%)')
        ax1.set_ylabel('Frequency')
        ax1.set_title('Returns Distribution', fontsize=12, fontweight='bold')
        ax1.legend()
        ax1.grid(True, alpha=0.3)
        
        # Q-Q plot
        from scipy import stats
        stats.probplot(returns, dist="norm", plot=ax2)
        ax2.set_title('Q-Q Plot (Normality Check)', fontsize=12, fontweight='bold')
        ax2.grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        
        return fig
    
    def plot_rolling_metrics(
        self,
        returns: np.ndarray,
        window: int = 60,
        dates: Optional[pd.DatetimeIndex] = None,
        save_path: Optional[str] = None
    ):
        """
        Plot 4: Rolling window metrics.
        
        Shows Sharpe, volatility, and drawdown over time.
        """
        fig, axes = plt.subplots(3, 1, figsize=(12, 10))
        
        x = dates if dates is not None else np.arange(len(returns))
        
        # Rolling Sharpe
        rolling_sharpe = pd.Series(returns).rolling(window).apply(
            lambda x: (x.mean() / x.std()) * np.sqrt(252) if x.std() > 0 else 0
        )
        axes[0].plot(x, rolling_sharpe, linewidth=1.5)
        axes[0].axhline(0, color='red', linestyle='--', alpha=0.5)
        axes[0].set_ylabel('Rolling Sharpe')
        axes[0].set_title(f'{window}-Day Rolling Metrics', fontsize=14, fontweight='bold')
        axes[0].grid(True, alpha=0.3)
        
        # Rolling volatility
        rolling_vol = pd.Series(returns).rolling(window).std() * np.sqrt(252) * 100
        axes[1].plot(x, rolling_vol, linewidth=1.5, color='orange')
        axes[1].set_ylabel('Rolling Volatility (%)')
        axes[1].grid(True, alpha=0.3)
        
        # Cumulative returns
        cumulative_returns = (1 + pd.Series(returns)).cumprod() - 1
        axes[2].plot(x, cumulative_returns * 100, linewidth=1.5, color='green')
        axes[2].set_ylabel('Cumulative Return (%)')
        axes[2].set_xlabel('Date' if dates is not None else 'Days')
        axes[2].grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        
        return fig
    
    def plot_monthly_returns_heatmap(
        self,
        returns: np.ndarray,
        dates: pd.DatetimeIndex,
        save_path: Optional[str] = None
    ):
        """
        Plot 5: Monthly returns heatmap.
        
        Calendar heatmap of monthly returns.
        """
        # Create DataFrame
        df = pd.DataFrame({'returns': returns}, index=dates)
        
        # Aggregate by month
        monthly = df.groupby([df.index.year, df.index.month]).sum()['returns'] * 100
        monthly_pivot = monthly.unstack(fill_value=0)
        
        fig, ax = plt.subplots(figsize=(12, 6))
        
        sns.heatmap(
            monthly_pivot,
            annot=True,
            fmt='.2f',
            cmap='RdYlGn',
            center=0,
            cbar_kws={'label': 'Return (%)'},
            ax=ax
        )
        
        ax.set_xlabel('Month')
        ax.set_ylabel('Year')
        ax.set_title('Monthly Returns (%)', fontsize=14, fontweight='bold')
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        
        return fig
    
    def plot_rl_learning_curve(
        self,
        episode_rewards: List[float],
        window: int = 100,
        save_path: Optional[str] = None
    ):
        """
        Plot 6: RL learning curve.
        
        Shows agent improvement over episodes.
        """
        fig, ax = plt.subplots(figsize=self.figsize)
        
        episodes = np.arange(len(episode_rewards))
        
        # Raw rewards
        ax.plot(episodes, episode_rewards, alpha=0.3, label='Raw Reward')
        
        # Moving average
        rolling_mean = pd.Series(episode_rewards).rolling(window, min_periods=1).mean()
        ax.plot(episodes, rolling_mean, linewidth=2, label=f'{window}-Episode MA')
        
        ax.set_xlabel('Episode')
        ax.set_ylabel('Episode Reward')
        ax.set_title('RL Learning Curve', fontsize=14, fontweight='bold')
        ax.legend()
        ax.grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        
        return fig
    
    def plot_portfolio_composition(
        self,
        weights_history: np.ndarray,
        asset_names: List[str],
        dates: Optional[pd.DatetimeIndex] = None,
        save_path: Optional[str] = None
    ):
        """
        Plot 7: Portfolio composition over time (stacked area).
        
        Multi-asset only.
        """
        fig, ax = plt.subplots(figsize=self.figsize)
        
        x = dates if dates is not None else np.arange(len(weights_history))
        
        ax.stackplot(
            x,
            *weights_history.T,
            labels=asset_names,
            alpha=0.8
        )
        
        ax.set_xlabel('Date' if dates is not None else 'Days')
        ax.set_ylabel('Portfolio Weight')
        ax.set_title('Portfolio Composition Over Time', fontsize=14, fontweight='bold')
        ax.legend(loc='upper left', bbox_to_anchor=(1, 1))
        ax.grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        
        return fig
    
    def create_dashboard(
        self,
        portfolio_values: np.ndarray,
        returns: np.ndarray,
        benchmark_values: Optional[np.ndarray] = None,
        dates: Optional[pd.DatetimeIndex] = None,
        save_dir: Optional[str] = None
    ):
        """
        Create complete dashboard with all plots.
        """
        if save_dir:
            save_dir = Path(save_dir)
            save_dir.mkdir(parents=True, exist_ok=True)
        
        plots = {}
        
        # Plot 1: Equity curve
        plots['equity'] = self.plot_equity_curve(
            portfolio_values,
            benchmark_values,
            dates,
            save_path=str(save_dir / "equity_curve.png") if save_dir else None
        )
        
        # Plot 2: Drawdown
        plots['drawdown'] = self.plot_drawdown(
            portfolio_values,
            dates,
            save_path=str(save_dir / "drawdown.png") if save_dir else None
        )
        
        # Plot 3: Returns distribution
        plots['distribution'] = self.plot_returns_distribution(
            returns,
            save_path=str(save_dir / "returns_distribution.png") if save_dir else None
        )
        
        # Plot 4: Rolling metrics
        plots['rolling'] = self.plot_rolling_metrics(
            returns,
            dates=dates,
            save_path=str(save_dir / "rolling_metrics.png") if save_dir else None
        )
        
        # Plot 5: Monthly heatmap (if dates provided)
        if dates is not None:
            plots['monthly'] = self.plot_monthly_returns_heatmap(
                returns,
                dates,
                save_path=str(save_dir / "monthly_heatmap.png") if save_dir else None
            )
        
        print(f"✅ Dashboard created with {len(plots)} plots")
        if save_dir:
            print(f"   Saved to: {save_dir}")
        
        return plots


# ============================================================================
# Example Usage
# ============================================================================

if __name__ == "__main__":
    # Simulate data
    np.random.seed(42)
    n_days = 252 * 2  # 2 years
    
    daily_returns = np.random.randn(n_days) * 0.01 + 0.0005
    portfolio_values = 100000 * np.cumprod(1 + daily_returns)
    
    dates = pd.date_range('2022-01-01', periods=n_days, freq='D')
    
    # Create visualizer
    viz = MetricsVisualizer()
    
    # Create all plots
    print("Creating dashboard...")
    plots = viz.create_dashboard(
        portfolio_values=portfolio_values,
        returns=daily_returns,
        dates=dates,
        save_dir="./plots"
    )
    
    plt.show()
