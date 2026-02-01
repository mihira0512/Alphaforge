"""Visualization utilities for portfolio evaluation."""

import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from typing import Optional


class PortfolioPlotter:
    """Generate portfolio performance visualizations."""
    
    def __init__(self, style='seaborn-v0_8-darkgrid'):
        """Initialize plotter with style."""
        try:
            plt.style.use(style)
        except:
            pass  # Use default if style not available
        
        sns.set_palette("husl")
    
    def plot_equity_curve(
        self,
        portfolio_values: np.ndarray,
        benchmark_values: Optional[np.ndarray] = None,
        save_path: Optional[str] = None
    ):
        """
        Plot portfolio value over time.
        
        Args:
            portfolio_values: Portfolio values
            benchmark_values: Optional benchmark
            save_path: Where to save
        """
        plt.figure(figsize=(12, 6))
        
        steps = np.arange(len(portfolio_values))
        
        # Agent performance
        plt.plot(steps, portfolio_values, label='SAC Agent', linewidth=2, color='#2E86AB')
        
        # Benchmark
        if benchmark_values is not None:
            plt.plot(steps, benchmark_values, label='Benchmark', 
                    linewidth=2, color='gray', linestyle='--', alpha=0.7)
        
        plt.xlabel('Trading Day', fontsize=12)
        plt.ylabel('Portfolio Value ($)', fontsize=12)
        plt.title('Portfolio Performance', fontsize=14, fontweight='bold')
        plt.legend(fontsize=11)
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.close()
    
    def plot_drawdown(
        self,
        portfolio_values: np.ndarray,
        save_path: Optional[str] = None
    ):
        """Plot drawdown over time."""
        # Compute drawdown
        cummax = np.maximum.accumulate(portfolio_values)
        drawdowns = (portfolio_values - cummax) / cummax * 100  # Percentage
        
        plt.figure(figsize=(12, 4))
        
        steps = np.arange(len(drawdowns))
        plt.fill_between(steps, drawdowns, 0, color='#A23B72', alpha=0.3, label='Drawdown')
        plt.plot(steps, drawdowns, color='#A23B72', linewidth=1.5)
        
        plt.xlabel('Trading Day', fontsize=12)
        plt.ylabel('Drawdown (%)', fontsize=12)
        plt.title('Risk Exposure Timeline', fontsize=14, fontweight='bold')
        plt.legend(fontsize=11)
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.close()
    
    def plot_weight_heatmap(
        self,
        weight_history: np.ndarray,
        asset_names: Optional[list] = None,
        save_path: Optional[str] = None
    ):
        """
        Plot portfolio weights as heatmap.
        
        Args:
            weight_history: (T, N) array of weights
            asset_names: List of asset names
            save_path: Where to save
        """
        plt.figure(figsize=(14, 6))
        
        # Transpose for visualization
        weight_matrix = weight_history.T
        
        if asset_names is None:
            n_assets = weight_matrix.shape[0]
            asset_names = [f'Asset {i+1}' for i in range(n_assets)]
        
        sns.heatmap(
            weight_matrix,
            cmap='YlGnBu',
            cbar_kws={'label': 'Portfolio Weight'},
            yticklabels=asset_names,
            xticklabels=False,
            vmin=0,
            vmax=1
        )
        
        plt.xlabel('Trading Day', fontsize=12)
        plt.ylabel('Assets', fontsize=12)
        plt.title('Asset Allocation Over Time', fontsize=14, fontweight='bold')
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.close()
    
    def plot_turnover(
        self,
        weight_history: np.ndarray,
        save_path: Optional[str] = None
    ):
        """Plot turnover over time."""
        # Compute turnover
        turnovers = []
        for t in range(1, len(weight_history)):
            turnover = np.sum(np.abs(weight_history[t] - weight_history[t-1]))
            turnovers.append(turnover)
        
        plt.figure(figsize=(12, 4))
        
        steps = np.arange(1, len(weight_history))
        plt.plot(steps, turnovers, linewidth=1.5, color='#F18F01', alpha=0.7)
        plt.axhline(np.mean(turnovers), color='#C73E1D', linestyle='--', 
                   linewidth=2, label=f'Mean: {np.mean(turnovers):.3f}')
        
        plt.xlabel('Trading Day', fontsize=12)
        plt.ylabel('Turnover', fontsize=12)
        plt.title('Trading Activity', fontsize=14, fontweight='bold')
        plt.legend(fontsize=11)
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.close()
    
    def plot_rolling_metrics(
        self,
        portfolio_values: np.ndarray,
        window: int = 60,
        save_path: Optional[str] = None
    ):
        """Plot rolling Sharpe and volatility."""
        returns = np.diff(portfolio_values) / portfolio_values[:-1]
        
        rolling_sharpes = []
        rolling_vols = []
        
        for i in range(len(returns)):
            if i < window:
                rolling_sharpes.append(np.nan)
                rolling_vols.append(np.nan)
            else:
                window_returns = returns[i-window:i]
                mean_ret = np.mean(window_returns)
                vol = np.std(window_returns)
                sharpe = (mean_ret / vol * np.sqrt(252)) if vol > 0 else 0
                
                rolling_sharpes.append(sharpe)
                rolling_vols.append(vol * np.sqrt(252))
        
        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 8))
        
        steps = np.arange(len(rolling_sharpes))
        
        # Rolling Sharpe
        ax1.plot(steps, rolling_sharpes, linewidth=1.5, color='#06A77D')
        ax1.axhline(0, color='black', linestyle='--', alpha=0.5)
        ax1.set_ylabel('Rolling Sharpe', fontsize=11)
        ax1.set_title(f'Rolling Sharpe Ratio ({window}-day window)', fontsize=13, fontweight='bold')
        ax1.grid(True, alpha=0.3)
        
        # Rolling Vol
        ax2.plot(steps, rolling_vols, linewidth=1.5, color='#6A4C93')
        ax2.set_xlabel('Trading Day', fontsize=11)
        ax2.set_ylabel('Annualized Volatility', fontsize=11)
        ax2.set_title(f'Rolling Volatility ({window}-day window)', fontsize=13, fontweight='bold')
        ax2.grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.close()
