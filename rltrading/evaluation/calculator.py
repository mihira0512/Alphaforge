"""
Comprehensive Metrics System for RL Trading Agents

Categories:
1. Performance Metrics: Returns, Sharpe, Sortino, etc.
2. Risk Metrics: Drawdown, VaR, CVaR, volatility
3. Stability Metrics: Win rate, trade consistency, policy stability
4. RL-Specific: Episode rewards, convergence, sample efficiency

All metrics are annualized where appropriate (252 trading days).
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Optional, Tuple
from dataclasses import dataclass, asdict
import json


# ============================================================================
# Metric Calculators
# ============================================================================

class PerformanceMetrics:
    """Performance metrics: Returns, ratios, growth."""
    
    @staticmethod
    def total_return(portfolio_values: np.ndarray) -> float:
        """Total return over period."""
        return (portfolio_values[-1] / portfolio_values[0]) - 1.0
    
    @staticmethod
    def annualized_return(portfolio_values: np.ndarray, trading_days: int = 252) -> float:
        """Annualized return (CAGR)."""
        total_return = (portfolio_values[-1] / portfolio_values[0]) - 1.0
        n_days = len(portfolio_values)
        years = n_days / trading_days
        
        if years > 0:
            return (1 + total_return) ** (1 / years) - 1.0
        return 0.0
    
    @staticmethod
    def sharpe_ratio(
        returns: np.ndarray,
        risk_free_rate: float = 0.02,
        trading_days: int = 252
    ) -> float:
        """
        Sharpe ratio: (R - Rf) / σ
        
        Annualized Sharpe = (mean_daily_return - daily_rf) / std_daily_return * sqrt(252)
        """
        if len(returns) < 2:
            return 0.0
        
        mean_return = np.mean(returns)
        std_return = np.std(returns, ddof=1)
        
        if std_return == 0:
            return 0.0
        
        # Annualize
        daily_rf = risk_free_rate / trading_days
        sharpe = (mean_return - daily_rf) / std_return * np.sqrt(trading_days)
        
        return sharpe
    
    @staticmethod
    def sortino_ratio(
        returns: np.ndarray,
        risk_free_rate: float = 0.02,
        trading_days: int = 252
    ) -> float:
        """
        Sortino ratio: (R - Rf) / σ_downside
        
        Only penalizes downside volatility.
        """
        if len(returns) < 2:
            return 0.0
        
        mean_return = np.mean(returns)
        downside_returns = returns[returns < 0]
        
        if len(downside_returns) == 0:
            return np.inf
        
        downside_std = np.std(downside_returns, ddof=1)
        
        if downside_std == 0:
            return 0.0
        
        # Annualize
        daily_rf = risk_free_rate / trading_days
        sortino = (mean_return - daily_rf) / downside_std * np.sqrt(trading_days)
        
        return sortino
    
    @staticmethod
    def calmar_ratio(
        annualized_return: float,
        max_drawdown: float
    ) -> float:
        """
        Calmar ratio: Annualized return / Max drawdown
        
        Measures return per unit of drawdown risk.
        """
        if max_drawdown == 0:
            return np.inf
        
        return annualized_return / abs(max_drawdown)
    
    @staticmethod
    def omega_ratio(
        returns: np.ndarray,
        threshold: float = 0.0
    ) -> float:
        """
        Omega ratio: Probability-weighted gains / losses above threshold.
        """
        gains = returns[returns > threshold] - threshold
        losses = threshold - returns[returns < threshold]
        
        if len(losses) == 0:
            return np.inf
        
        return np.sum(gains) / np.sum(losses) if np.sum(losses) > 0 else 0.0


class RiskMetrics:
    """Risk metrics: Drawdown, VaR, CVaR, volatility."""
    
    @staticmethod
    def annualized_volatility(returns: np.ndarray, trading_days: int = 252) -> float:
        """Annualized volatility."""
        if len(returns) < 2:
            return 0.0
        
        return np.std(returns, ddof=1) * np.sqrt(trading_days)
    
    @staticmethod
    def max_drawdown(portfolio_values: np.ndarray) -> float:
        """
        Maximum drawdown: Largest peak-to-trough decline.
        
        Returns negative value (e.g., -0.15 for 15% drawdown).
        """
        cummax = np.maximum.accumulate(portfolio_values)
        drawdowns = (portfolio_values - cummax) / cummax
        
        return np.min(drawdowns)
    
    @staticmethod
    def drawdown_duration(portfolio_values: np.ndarray) -> int:
        """Longest drawdown duration (in days)."""
        cummax = np.maximum.accumulate(portfolio_values)
        drawdowns = portfolio_values < cummax
        
        # Find longest consecutive True sequence
        max_duration = 0
        current_duration = 0
        
        for in_drawdown in drawdowns:
            if in_drawdown:
                current_duration += 1
                max_duration = max(max_duration, current_duration)
            else:
                current_duration = 0
        
        return max_duration
    
    @staticmethod
    def value_at_risk(
        returns: np.ndarray,
        confidence: float = 0.95
    ) -> float:
        """
        Value at Risk (VaR): Quantile of loss distribution.
        
        Returns negative value (e.g., -0.03 for 3% VaR).
        """
        if len(returns) == 0:
            return 0.0
        
        return np.percentile(returns, (1 - confidence) * 100)
    
    @staticmethod
    def conditional_var(
        returns: np.ndarray,
        confidence: float = 0.95
    ) -> float:
        """
        Conditional VaR (CVaR/Expected Shortfall): Mean of losses beyond VaR.
        
        Returns negative value (e.g., -0.05 for 5% CVaR).
        """
        if len(returns) == 0:
            return 0.0
        
        var = np.percentile(returns, (1 - confidence) * 100)
        tail_losses = returns[returns <= var]
        
        if len(tail_losses) == 0:
            return var
        
        return np.mean(tail_losses)
    
    @staticmethod
    def downside_deviation(returns: np.ndarray, trading_days: int = 252) -> float:
        """Downside deviation (semi-deviation)."""
        downside_returns = returns[returns < 0]
        
        if len(downside_returns) == 0:
            return 0.0
        
        return np.std(downside_returns, ddof=1) * np.sqrt(trading_days)
    
    @staticmethod
    def tail_ratio(returns: np.ndarray) -> float:
        """
        Tail ratio: 95th percentile / 5th percentile.
        
        Measures upside vs downside tail.
        """
        p95 = np.percentile(returns, 95)
        p5 = np.percentile(returns, 5)
        
        if p5 == 0:
            return np.inf
        
        return abs(p95 / p5)


class StabilityMetrics:
    """Stability metrics: Win rate, consistency, policy stability."""
    
    @staticmethod
    def win_rate(returns: np.ndarray) -> float:
        """Percentage of positive return days."""
        if len(returns) == 0:
            return 0.0
        
        return np.sum(returns > 0) / len(returns)
    
    @staticmethod
    def profit_factor(returns: np.ndarray) -> float:
        """
        Profit factor: Sum of gains / Sum of losses.
        
        > 1: Profitable, < 1: Unprofitable
        """
        gains = np.sum(returns[returns > 0])
        losses = abs(np.sum(returns[returns < 0]))
        
        if losses == 0:
            return np.inf
        
        return gains / losses
    
    @staticmethod
    def stability(portfolio_values: np.ndarray) -> float:
        """
        Stability: R² of linear regression of log portfolio value vs time.
        
        Measures consistency of growth (1.0 = perfectly linear).
        """
        if len(portfolio_values) < 2:
            return 0.0
        
        log_values = np.log(portfolio_values)
        x = np.arange(len(log_values))
        
        # Linear regression
        coeffs = np.polyfit(x, log_values, 1)
        fitted = np.polyval(coeffs, x)
        
        # R² calculation
        ss_res = np.sum((log_values - fitted) ** 2)
        ss_tot = np.sum((log_values - np.mean(log_values)) ** 2)
        
        if ss_tot == 0:
            return 0.0
        
        r_squared = 1 - (ss_res / ss_tot)
        
        return max(0.0, r_squared)
    
    @staticmethod
    def recovery_factor(total_return: float, max_drawdown: float) -> float:
        """
        Recovery factor: Total return / Max drawdown.
        
        Similar to Calmar but uses total return instead of annualized.
        """
        if max_drawdown == 0:
            return np.inf
        
        return total_return / abs(max_drawdown)
    
    @staticmethod
    def ulcer_index(portfolio_values: np.ndarray) -> float:
        """
        Ulcer index: RMS of drawdowns.
        
        Measures severity and duration of drawdowns.
        """
        cummax = np.maximum.accumulate(portfolio_values)
        drawdowns = (portfolio_values - cummax) / cummax
        
        return np.sqrt(np.mean(drawdowns ** 2))


class RLMetrics:
    """RL-specific metrics: Episode rewards, convergence, sample efficiency."""
    
    @staticmethod
    def mean_episode_reward(episode_rewards: List[float]) -> float:
        """Mean reward per episode."""
        return np.mean(episode_rewards) if episode_rewards else 0.0
    
    @staticmethod
    def std_episode_reward(episode_rewards: List[float]) -> float:
        """Standard deviation of episode rewards."""
        return np.std(episode_rewards) if len(episode_rewards) > 1 else 0.0
    
    @staticmethod
    def reward_improvement(episode_rewards: List[float], window: int = 100) -> float:
        """
        Reward improvement: Slope of recent episodes.
        
        Positive = improving, negative = degrading.
        """
        if len(episode_rewards) < window:
            return 0.0
        
        recent = episode_rewards[-window:]
        x = np.arange(len(recent))
        
        coeffs = np.polyfit(x, recent, 1)
        return coeffs[0]  # Slope
    
    @staticmethod
    def convergence_rate(episode_rewards: List[float], threshold: float = 0.01) -> int:
        """
        Convergence rate: Episodes until stable performance.
        
        Stable = rolling std < threshold for 100 episodes.
        """
        if len(episode_rewards) < 100:
            return len(episode_rewards)
        
        for i in range(100, len(episode_rewards)):
            window = episode_rewards[i-100:i]
            if np.std(window) < threshold:
                return i
        
        return len(episode_rewards)
    
    @staticmethod
    def sample_efficiency(
        total_reward: float,
        total_timesteps: int
    ) -> float:
        """Sample efficiency: Reward per timestep."""
        if total_timesteps == 0:
            return 0.0
        
        return total_reward / total_timesteps


# ============================================================================
# Comprehensive Metrics Calculator
# ============================================================================

@dataclass
class MetricsReport:
    """Complete metrics report."""
    
    # Performance
    total_return: float
    annualized_return: float
    sharpe_ratio: float
    sortino_ratio: float
    calmar_ratio: float
    omega_ratio: float
    
    # Risk
    annualized_volatility: float
    max_drawdown: float
    drawdown_duration: int
    value_at_risk_95: float
    conditional_var_95: float
    downside_deviation: float
    tail_ratio: float
    
    # Stability
    win_rate: float
    profit_factor: float
    stability: float
    recovery_factor: float
    ulcer_index: float
    
    # RL-specific (optional)
    mean_episode_reward: Optional[float] = None
    std_episode_reward: Optional[float] = None
    reward_improvement: Optional[float] = None
    convergence_rate: Optional[int] = None
    
    def to_dict(self) -> Dict:
        """Convert to dictionary."""
        return asdict(self)
    
    def to_json(self, filepath: str):
        """Save to JSON."""
        with open(filepath, 'w') as f:
            json.dump(self.to_dict(), f, indent=2)
    
    def summary(self) -> str:
        """Human-readable summary."""
        return f"""
Metrics Summary
===============
Performance:
  Total Return:      {self.total_return*100:>7.2f}%
  Annual Return:     {self.annualized_return*100:>7.2f}%
  Sharpe Ratio:      {self.sharpe_ratio:>7.2f}
  Sortino Ratio:     {self.sortino_ratio:>7.2f}
  Calmar Ratio:      {self.calmar_ratio:>7.2f}

Risk:
  Annual Volatility: {self.annualized_volatility*100:>7.2f}%
  Max Drawdown:      {self.max_drawdown*100:>7.2f}%
  VaR (95%):         {self.value_at_risk_95*100:>7.2f}%
  CVaR (95%):        {self.conditional_var_95*100:>7.2f}%

Stability:
  Win Rate:          {self.win_rate*100:>7.2f}%
  Profit Factor:     {self.profit_factor:>7.2f}
  Stability (R²):    {self.stability:>7.2f}
        """.strip()


class MetricsCalculator:
    """Calculate all metrics from trading results."""
    
    def __init__(self, risk_free_rate: float = 0.02, trading_days: int = 252):
        self.risk_free_rate = risk_free_rate
        self.trading_days = trading_days
    
    def calculate_all(
        self,
        portfolio_values: np.ndarray,
        returns: Optional[np.ndarray] = None,
        episode_rewards: Optional[List[float]] = None,
        total_timesteps: Optional[int] = None
    ) -> MetricsReport:
        """
        Calculate all metrics.
        
        Args:
            portfolio_values: Portfolio value over time
            returns: Daily returns (if None, computed from portfolio_values)
            episode_rewards: RL episode rewards (optional)
            total_timesteps: Total training timesteps (optional)
        """
        # Compute returns if not provided
        if returns is None:
            returns = np.diff(portfolio_values) / portfolio_values[:-1]
        
        # Performance metrics
        total_return = PerformanceMetrics.total_return(portfolio_values)
        annualized_return = PerformanceMetrics.annualized_return(
            portfolio_values, self.trading_days
        )
        sharpe = PerformanceMetrics.sharpe_ratio(
            returns, self.risk_free_rate, self.trading_days
        )
        sortino = PerformanceMetrics.sortino_ratio(
            returns, self.risk_free_rate, self.trading_days
        )
        max_dd = RiskMetrics.max_drawdown(portfolio_values)
        calmar = PerformanceMetrics.calmar_ratio(annualized_return, max_dd)
        omega = PerformanceMetrics.omega_ratio(returns)
        
        # Risk metrics
        volatility = RiskMetrics.annualized_volatility(returns, self.trading_days)
        dd_duration = RiskMetrics.drawdown_duration(portfolio_values)
        var_95 = RiskMetrics.value_at_risk(returns, 0.95)
        cvar_95 = RiskMetrics.conditional_var(returns, 0.95)
        downside_dev = RiskMetrics.downside_deviation(returns, self.trading_days)
        tail_ratio = RiskMetrics.tail_ratio(returns)
        
        # Stability metrics
        win_rate = StabilityMetrics.win_rate(returns)
        profit_factor = StabilityMetrics.profit_factor(returns)
        stability = StabilityMetrics.stability(portfolio_values)
        recovery = StabilityMetrics.recovery_factor(total_return, max_dd)
        ulcer = StabilityMetrics.ulcer_index(portfolio_values)
        
        # RL metrics (if available)
        rl_metrics = {}
        if episode_rewards is not None:
            rl_metrics['mean_episode_reward'] = RLMetrics.mean_episode_reward(episode_rewards)
            rl_metrics['std_episode_reward'] = RLMetrics.std_episode_reward(episode_rewards)
            rl_metrics['reward_improvement'] = RLMetrics.reward_improvement(episode_rewards)
            rl_metrics['convergence_rate'] = RLMetrics.convergence_rate(episode_rewards)
        
        return MetricsReport(
            # Performance
            total_return=total_return,
            annualized_return=annualized_return,
            sharpe_ratio=sharpe,
            sortino_ratio=sortino,
            calmar_ratio=calmar,
            omega_ratio=omega,
            # Risk
            annualized_volatility=volatility,
            max_drawdown=max_dd,
            drawdown_duration=dd_duration,
            value_at_risk_95=var_95,
            conditional_var_95=cvar_95,
            downside_deviation=downside_dev,
            tail_ratio=tail_ratio,
            # Stability
            win_rate=win_rate,
            profit_factor=profit_factor,
            stability=stability,
            recovery_factor=recovery,
            ulcer_index=ulcer,
            # RL
            **rl_metrics
        )


# ============================================================================
# Example Usage
# ============================================================================

if __name__ == "__main__":
    # Simulate trading results
    np.random.seed(42)
    
    # Generate portfolio values (trending up with volatility)
    n_days = 252  # 1 year
    daily_returns = np.random.randn(n_days) * 0.01 + 0.0005  # Mean 0.05%, vol 1%
    portfolio_values = 100000 * np.cumprod(1 + daily_returns)
    
    # Calculate metrics
    calculator = MetricsCalculator()
    metrics = calculator.calculate_all(portfolio_values)
    
    print(metrics.summary())
    
    # Save to file
    metrics.to_json("metrics_report.json")
    print("\n✅ Metrics saved to metrics_report.json")
