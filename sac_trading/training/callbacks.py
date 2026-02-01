"""Custom callbacks for SAC trading."""

from stable_baselines3.common.callbacks import BaseCallback
import numpy as np


class TradingMetricsCallback(BaseCallback):
    """
    Log trading-specific metrics during training.
    
    Logs:
    - Portfolio value
    - Drawdown
    - Number of positions
    - Concentration (HHI)
    - Cash fraction
    """
    
    def __init__(self, verbose: int = 0):
        super().__init__(verbose)
        self.episode_returns = []
        self.episode_values = []
    
    def _on_step(self) -> bool:
        """Called at each environment step."""
        
        # Get info from environment
        if len(self.locals.get('infos', [])) > 0:
            info = self.locals['infos'][0]
            
            # Log step-level metrics
            if 'portfolio_value' in info:
                self.logger.record("trading/portfolio_value", info['portfolio_value'])
            
            if 'drawdown' in info:
                self.logger.record("trading/drawdown", info['drawdown'])
            
            if 'num_positions' in info:
                self.logger.record("trading/num_positions", info['num_positions'])
            
            if 'concentration' in info:
                self.logger.record("trading/concentration_hhi", info['concentration'])
            
            if 'cash_fraction' in info:
                self.logger.record("trading/cash_fraction", info['cash_fraction'])
            
            if 'total_return' in info:
                self.logger.record("trading/total_return_pct", info['total_return'] * 100)
        
        return True
    
    def _on_rollout_end(self) -> None:
        """Called at end of rollout."""
        # Can add summary statistics here if needed
        pass
