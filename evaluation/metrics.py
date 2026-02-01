"""
Financial Performance Metrics

Implements standard financial metrics for evaluating trading strategies:
- Sharpe Ratio: Risk-adjusted returns
- Sortino Ratio: Downside risk-adjusted returns
- Calmar Ratio: Return over maximum drawdown
- Maximum Drawdown: Worst peak-to-trough decline
- Volatility: Standard deviation of returns
- Win Rate: Proportion of profitable periods

All metrics are computed in a financially rigorous manner with
proper annualization for daily data.
"""

import numpy as np
import pandas as pd
from typing import Dict, Union, Optional


def sharpe_ratio(
    returns: Union[np.ndarray, pd.Series],
    risk_free_rate: float = 0.0,
    annualize: bool = True,
    periods_per_year: int = 252
) -> float:
    """
    Compute Sharpe ratio.
    
    SR = E[R - R_f] / σ[R]
    
    Args:
        returns: Array of returns
        risk_free_rate: Risk-free rate (annualized if annualize=True)
        annualize: Whether to annualize the result
        periods_per_year: Number of periods per year (252 for daily)
        
    Returns:
        Sharpe ratio
    """
    if len(returns) < 2:
        return 0.0
    
    returns = np.asarray(returns)
    
    # Adjust risk-free rate to per-period if provided as annualized
    if annualize and risk_free_rate > 0:
        rf_per_period = (1 + risk_free_rate) ** (1 / periods_per_year) - 1
    else:
        rf_per_period = risk_free_rate
    
    excess_returns = returns - rf_per_period
    mean_excess = np.mean(excess_returns)
    std_excess = np.std(excess_returns, ddof=1)
    
    if std_excess == 0:
        return 0.0
    
    sharpe = mean_excess / std_excess
    
    if annualize:
        sharpe *= np.sqrt(periods_per_year)
    
    return sharpe


def sortino_ratio(
    returns: Union[np.ndarray, pd.Series],
    risk_free_rate: float = 0.0,
    target_return: float = 0.0,
    annualize: bool = True,
    periods_per_year: int = 252
) -> float:
    """
    Compute Sortino ratio (downside risk-adjusted returns).
    
    Sortino = E[R - R_f] / σ_downside[R]
    
    where σ_downside only considers returns below target.
    
    Args:
        returns: Array of returns
        risk_free_rate: Risk-free rate
        target_return: Target return for downside calculation
        annualize: Whether to annualize
        periods_per_year: Number of periods per year
        
    Returns:
        Sortino ratio
    """
    if len(returns) < 2:
        return 0.0
    
    returns = np.asarray(returns)
    
    # Excess returns
    if annualize and risk_free_rate > 0:
        rf_per_period = (1 + risk_free_rate) ** (1 / periods_per_year) - 1
    else:
        rf_per_period = risk_free_rate
    
    excess_returns = returns - rf_per_period
    mean_excess = np.mean(excess_returns)
    
    # Downside deviation (only negative excess returns)
    downside_returns = excess_returns[excess_returns < target_return] - target_return
    
    if len(downside_returns) == 0:
        return 0.0
    
    downside_std = np.sqrt(np.mean(downside_returns ** 2))
    
    if downside_std == 0:
        return 0.0
    
    sortino = mean_excess / downside_std
    
    if annualize:
        sortino *= np.sqrt(periods_per_year)
    
    return sortino


def max_drawdown(
    portfolio_values: Union[np.ndarray, pd.Series]
) -> float:
    """
    Compute maximum drawdown.
    
    MDD = min_t [(V_t - V_{max,t}) / V_{max,t}]
    
    where V_{max,t} = max(V_0, ..., V_t)
    
    Args:
        portfolio_values: Time series of portfolio values
        
    Returns:
        Maximum drawdown (negative value, e.g., -0.2 for 20% drawdown)
    """
    if len(portfolio_values) < 2:
        return 0.0
    
    values = np.asarray(portfolio_values)
    running_max = np.maximum.accumulate(values)
    
    # Drawdown at each point
    drawdown = (values - running_max) / running_max
    
    return np.min(drawdown)


def calmar_ratio(
    returns: Union[np.ndarray, pd.Series],
    portfolio_values: Optional[Union[np.ndarray, pd.Series]] = None,
    annualize: bool = True,
    periods_per_year: int = 252
) -> float:
    """
    Compute Calmar ratio.
    
    Calmar = Annualized Return / |Max Drawdown|
    
    Args:
        returns: Array of returns
        portfolio_values: Portfolio values (if None, computed from returns)
        annualize: Whether to annualize returns
        periods_per_year: Number of periods per year
        
    Returns:
        Calmar ratio
    """
    if len(returns) < 2:
        return 0.0
    
    returns = np.asarray(returns)
    
    # Compute annualized return
    if annualize:
        mean_return = np.mean(returns)
        ann_return = (1 + mean_return) ** periods_per_year - 1
    else:
        ann_return = np.mean(returns)
    
    # Compute max drawdown
    if portfolio_values is None:
        # Reconstruct from returns
        portfolio_values = np.cumprod(1 + returns)
    
    mdd = max_drawdown(portfolio_values)
    
    if mdd == 0:
        return 0.0
    
    calmar = ann_return / abs(mdd)
    
    return calmar


def annualized_return(
    returns: Union[np.ndarray, pd.Series],
    periods_per_year: int = 252
) -> float:
    """
    Compute annualized return.
    
    R_ann = (1 + R_mean)^{periods_per_year} - 1
    
    Or alternatively from cumulative return:
    R_ann = (V_final / V_initial)^{1/years} - 1
    """
    if len(returns) == 0:
        return 0.0
    
    returns = np.asarray(returns)
    mean_return = np.mean(returns)
    
    ann_ret = (1 + mean_return) ** periods_per_year - 1
    
    return ann_ret


def annualized_volatility(
    returns: Union[np.ndarray, pd.Series],
    periods_per_year: int = 252
) -> float:
    """
    Compute annualized volatility.
    
    σ_ann = σ_daily * sqrt(periods_per_year)
    """
    if len(returns) < 2:
        return 0.0
    
    returns = np.asarray(returns)
    vol = np.std(returns, ddof=1)
    
    ann_vol = vol * np.sqrt(periods_per_year)
    
    return ann_vol


def win_rate(returns: Union[np.ndarray, pd.Series]) -> float:
    """
    Compute win rate (proportion of positive returns).
    
    Args:
        returns: Array of returns
        
    Returns:
        Win rate between 0 and 1
    """
    if len(returns) == 0:
        return 0.0
    
    returns = np.asarray(returns)
    wins = np.sum(returns > 0)
    
    return wins / len(returns)


def compute_all_metrics(
    returns: Union[np.ndarray, pd.Series],
    portfolio_values: Optional[Union[np.ndarray, pd.Series]] = None,
    risk_free_rate: float = 0.0,
    periods_per_year: int = 252
) -> Dict[str, float]:
    """
    Compute all performance metrics at once.
    
    Args:
        returns: Array of returns
        portfolio_values: Portfolio values (optional, computed from returns if None)
        risk_free_rate: Risk-free rate (annualized)
        periods_per_year: Number of periods per year
        
    Returns:
        Dictionary of all metrics
    """
    if portfolio_values is None and len(returns) > 0:
        # Reconstruct portfolio values from returns
        portfolio_values = np.cumprod(1 + np.asarray(returns)) * 100000  # Arbitrary initial value
    
    metrics = {
        'total_return': np.prod(1 + np.asarray(returns)) - 1 if len(returns) > 0 else 0.0,
        'annualized_return': annualized_return(returns, periods_per_year),
        'annualized_volatility': annualized_volatility(returns, periods_per_year),
        'sharpe_ratio': sharpe_ratio(returns, risk_free_rate, annualize=True, periods_per_year=periods_per_year),
        'sortino_ratio': sortino_ratio(returns, risk_free_rate, annualize=True, periods_per_year=periods_per_year),
        'max_drawdown': max_drawdown(portfolio_values) if portfolio_values is not None else 0.0,
        'calmar_ratio': calmar_ratio(returns, portfolio_values, annualize=True, periods_per_year=periods_per_year),
        'win_rate': win_rate(returns),
    }
    
    return metrics


def print_metrics(metrics: Dict[str, float], title: str = "Performance Metrics"):
    """
    Pretty-print performance metrics.
    
    Args:
        metrics: Dictionary of metrics from compute_all_metrics
        title: Title for the output
    """
    print(f"\n{'='*50}")
    print(f"{title:^50}")
    print(f"{'='*50}")
    
    # Format each metric
    print(f"Total Return:          {metrics['total_return']:>10.2%}")
    print(f"Annualized Return:     {metrics['annualized_return']:>10.2%}")
    print(f"Annualized Volatility: {metrics['annualized_volatility']:>10.2%}")
    print(f"Sharpe Ratio:          {metrics['sharpe_ratio']:>10.2f}")
    print(f"Sortino Ratio:         {metrics['sortino_ratio']:>10.2f}")
    print(f"Calmar Ratio:          {metrics['calmar_ratio']:>10.2f}")
    print(f"Maximum Drawdown:      {metrics['max_drawdown']:>10.2%}")
    print(f"Win Rate:              {metrics['win_rate']:>10.2%}")
    print(f"{'='*50}\n")


def compare_strategies(
    metrics_dict: Dict[str, Dict[str, float]],
    highlight_best: bool = True
):
    """
    Compare multiple strategies side-by-side.
    
    Args:
        metrics_dict: Dict mapping strategy names to their metrics
        highlight_best: Whether to highlight best value for each metric
    """
    import pandas as pd
    
    # Create DataFrame
    df = pd.DataFrame(metrics_dict).T
    
    print(f"\n{'='*80}")
    print(f"{'Strategy Comparison':^80}")
    print(f"{'='*80}\n")
    
    # Format and display
    pd.options.display.float_format = '{:.4f}'.format
    print(df.to_string())
    
    if highlight_best:
        print(f"\n{'Best Performance':^80}")
        print("-" * 80)
        
        # Find best for each metric (handle drawdown being negative)
        for col in df.columns:
            if col == 'max_drawdown':
                best_idx = df[col].idxmax()  # Less negative is better
            else:
                best_idx = df[col].idxmax()
            
            print(f"{col:30s}: {best_idx:20s} ({df.loc[best_idx, col]:.4f})")
    
    print(f"{'='*80}\n")
