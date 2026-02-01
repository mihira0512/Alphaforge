"""Portfolio performance metrics computation."""

import numpy as np
from typing import Dict
from datetime import datetime


class PortfolioMetrics:
    """Compute comprehensive portfolio performance metrics."""
    
    TRADING_DAYS_PER_YEAR = 252
    
    @staticmethod
    def compute_all(results: Dict, risk_free_rate: float = 0.02) -> Dict:
        """
        Compute all metrics from evaluation results.
        
        Args:
            results: Dict with 'portfolio_values' and 'weights'
            risk_free_rate: Annual risk-free rate
            
        Returns:
            Dictionary of all metrics
        """
        portfolio_values = results['portfolio_values']
        weights = results['weights']
        
        metrics = {
            'evaluation_date': datetime.now().isoformat(),
            'episode_length': len(portfolio_values),
            'initial_value': float(portfolio_values[0]),
            'final_value': float(portfolio_values[-1]),
            
            'returns': PortfolioMetrics._compute_return_metrics(portfolio_values),
            'risk': PortfolioMetrics._compute_risk_metrics(portfolio_values),
            'risk_adjusted': PortfolioMetrics._compute_risk_adjusted_metrics(
                portfolio_values, risk_free_rate
            ),
            'trading': PortfolioMetrics._compute_trading_metrics(weights),
        }
        
        return metrics
    
    @staticmethod
    def _compute_return_metrics(portfolio_values: np.ndarray) -> Dict:
        """Compute return-based metrics."""
        initial = portfolio_values[0]
        final = portfolio_values[-1]
        
        # Cumulative return
        cum_return = (final - initial) / initial
        
        # Annualized return
        n_days = len(portfolio_values)
        years = n_days / PortfolioMetrics.TRADING_DAYS_PER_YEAR
        ann_return = (1 + cum_return) ** (1 / years) - 1 if years > 0 else 0.0
        
        # Mean episode return
        returns = np.diff(portfolio_values) / portfolio_values[:-1]
        mean_return = float(np.mean(returns))
        
        return {
            'cumulative_return': float(cum_return),
            'annualized_return': float(ann_return),
            'mean_daily_return': mean_return,
        }
    
    @staticmethod
    def _compute_risk_metrics(portfolio_values: np.ndarray) -> Dict:
        """Compute risk metrics."""
        returns = np.diff(portfolio_values) / portfolio_values[:-1]
        
        # Volatility
        daily_vol = np.std(returns)
        ann_vol = daily_vol * np.sqrt(PortfolioMetrics.TRADING_DAYS_PER_YEAR)
        
        # Maximum drawdown
        cummax = np.maximum.accumulate(portfolio_values)
        drawdowns = (portfolio_values - cummax) / cummax
        max_dd = float(np.min(drawdowns))
        
        # Drawdown duration
        underwater = portfolio_values < cummax
        durations = []
        current = 0
        for is_underwater in underwater:
            if is_underwater:
                current += 1
            else:
                if current > 0:
                    durations.append(current)
                current = 0
        if current > 0:  # Still underwater at end
            durations.append(current)
        
        max_dd_duration = max(durations) if durations else 0
        
        # Downside deviation
        downside_returns = returns[returns < 0]
        downside_vol = np.std(downside_returns) if len(downside_returns) > 0 else 0.0
        ann_downside_vol = downside_vol * np.sqrt(PortfolioMetrics.TRADING_DAYS_PER_YEAR)
        
        return {
            'annualized_volatility': float(ann_vol),
            'max_drawdown': max_dd,
            'max_drawdown_duration': int(max_dd_duration),
            'downside_volatility': float(ann_downside_vol),
        }
    
    @staticmethod
    def _compute_risk_adjusted_metrics(
        portfolio_values: np.ndarray,
        risk_free_rate: float
    ) -> Dict:
        """Compute risk-adjusted performance metrics."""
        returns = np.diff(portfolio_values) / portfolio_values[:-1]
        
        # Annualized metrics
        mean_return = np.mean(returns) * PortfolioMetrics.TRADING_DAYS_PER_YEAR
        vol = np.std(returns) * np.sqrt(PortfolioMetrics.TRADING_DAYS_PER_YEAR)
        
        # Sharpe ratio
        sharpe = (mean_return - risk_free_rate) / vol if vol > 0 else 0.0
        
        # Sortino ratio (downside risk)
        downside_returns = returns[returns < 0]
        downside_vol = np.std(downside_returns) * np.sqrt(PortfolioMetrics.TRADING_DAYS_PER_YEAR) \
            if len(downside_returns) > 0 else 1e-8
        sortino = (mean_return - risk_free_rate) / downside_vol
        
        # Calmar ratio (return / max drawdown)
        n_days = len(portfolio_values)
        years = n_days / PortfolioMetrics.TRADING_DAYS_PER_YEAR
        cum_return = (portfolio_values[-1] - portfolio_values[0]) / portfolio_values[0]
        ann_return = (1 + cum_return) ** (1 / years) - 1 if years > 0 else 0.0
        
        cummax = np.maximum.accumulate(portfolio_values)
        drawdowns = (portfolio_values - cummax) / cummax
        max_dd = abs(np.min(drawdowns))
        
        calmar = ann_return / max_dd if max_dd > 0 else 0.0
        
        return {
            'sharpe_ratio': float(sharpe),
            'sortino_ratio': float(sortino),
            'calmar_ratio': float(calmar),
        }
    
    @staticmethod
    def _compute_trading_metrics(weights: np.ndarray) -> Dict:
        """Compute trading activity metrics."""
        # Turnover
        turnovers = []
        for t in range(1, len(weights)):
            turnover = np.sum(np.abs(weights[t] - weights[t-1]))
            turnovers.append(turnover)
        avg_turnover = float(np.mean(turnovers)) if turnovers else 0.0
        
        # Concentration (HHI)
        hhis = []
        for w in weights:
            hhi = np.sum(w ** 2)
            hhis.append(hhi)
        avg_hhi = float(np.mean(hhis))
        
        # Active positions
        threshold = 0.01
        active_positions = []
        for w in weights:
            n_active = np.sum(w > threshold)
            active_positions.append(n_active)
        avg_active = float(np.mean(active_positions))
        
        return {
            'average_turnover': avg_turnover,
            'average_concentration_hhi': avg_hhi,
            'average_active_positions': avg_active,
        }
    
    @staticmethod
    def compute_drawdown_timeline(portfolio_values: np.ndarray) -> np.ndarray:
        """Compute drawdown at each timestep."""
        cummax = np.maximum.accumulate(portfolio_values)
        drawdowns = (portfolio_values - cummax) / cummax
        return drawdowns
    
    @staticmethod
    def compute_rolling_volatility(
        portfolio_values: np.ndarray,
        window: int = 20
    ) -> np.ndarray:
        """Compute rolling volatility."""
        returns = np.diff(portfolio_values) / portfolio_values[:-1]
        
        rolling_vol = []
        for i in range(len(returns)):
            if i < window:
                rolling_vol.append(np.nan)
            else:
                window_returns = returns[i-window:i]
                rolling_vol.append(np.std(window_returns))
        
        return np.array(rolling_vol)
