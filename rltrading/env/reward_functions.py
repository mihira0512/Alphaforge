"""Production reward functions for RL trading."""

import numpy as np
from typing import Dict
from dataclasses import dataclass


@dataclass
class RewardConfig:
    """Reward function configuration."""
    
    # Primary return
    return_scale: float = 1.0
    use_log_returns: bool = True
    
    # Risk penalties
    volatility_penalty: float = 0.5
    drawdown_penalty: float = 1.0
    var_penalty: float = 0.3
    
    # Position penalties
    turnover_penalty: float = 0.1
    concentration_penalty: float = 0.2
    leverage_penalty: float = 0.5
    
    # Stability
    reward_clip: float = 10.0
    reward_normalization: bool = True
    
    # Capital preservation
    bankruptcy_penalty: float = -100.0
    drawdown_threshold: float = 0.2


class ProductionRewardFunction:
    """
    Production reward with multiple components:
    - Returns (log or linear)
    - Risk penalties (vol, DD, VaR)
    - Position penalties (turnover, concentration)
    - Capital preservation penalties
    """
    
    def __init__(self, config: RewardConfig):
        self.config = config
        self.reward_history = []
        self.reward_mean = 0.0
        self.reward_std = 1.0
    
    def compute(
        self,
        portfolio_return: float,
        portfolio_value: float,
        prev_value: float,
        weights: np.ndarray,
        prev_weights: np.ndarray,
        state_info: Dict
    ) -> float:
        """Compute total reward from all components."""
        
        # 1. Return component
        if self.config.use_log_returns and prev_value > 0:
            return_reward = np.log(portfolio_value / prev_value) * self.config.return_scale
        else:
            return_reward = portfolio_return * self.config.return_scale
        
        # 2. Risk penalties
        risk_penalty = 0.0
        risk_penalty += self.config.volatility_penalty * state_info.get('rolling_volatility', 0.0)
        risk_penalty += self.config.drawdown_penalty * np.sqrt(abs(state_info.get('current_drawdown', 0.0)))
        risk_penalty += self.config.var_penalty * abs(state_info.get('value_at_risk', 0.0))
        
        # 3. Position penalties
        position_penalty = 0.0
        turnover = np.sum(np.abs(weights - prev_weights))
        position_penalty += self.config.turnover_penalty * turnover
        
        # Concentration (Herfindahl)
        herfindahl = np.sum(weights ** 2)
        n_assets = len(weights)
        if n_assets > 1:
            normalized_h = (herfindahl - 1/n_assets) / (1 - 1/n_assets + 1e-8)
            position_penalty += self.config.concentration_penalty * normalized_h
        
        # Leverage
        leverage = state_info.get('leverage', 1.0)
        if leverage > 1.0:
            position_penalty += self.config.leverage_penalty * ((leverage - 1.0) ** 2)
        
        # 4. Capital preservation
        capital_penalty = 0.0
        if portfolio_value <= 0:
            capital_penalty = self.config.bankruptcy_penalty
        else:
            dd = abs(state_info.get('current_drawdown', 0.0))
            if dd > self.config.drawdown_threshold:
                capital_penalty -= 10.0 * ((dd - self.config.drawdown_threshold) ** 2)
        
        # Combine
        total_reward = return_reward - risk_penalty - position_penalty + capital_penalty
        
        # Stabilize
        total_reward = np.clip(total_reward, -self.config.reward_clip, self.config.reward_clip)
        
        # Normalize (after warmup)
        if self.config.reward_normalization and len(self.reward_history) > 100:
            total_reward = (total_reward - self.reward_mean) / (self.reward_std + 1e-8)
        
        # Track
        self.reward_history.append(total_reward)
        if len(self.reward_history) > 1000:
            self.reward_history = self.reward_history[-1000:]
        
        if len(self.reward_history) > 10:
            self.reward_mean = np.mean(self.reward_history)
            self.reward_std = np.std(self.reward_history)
        
        return total_reward


class SimpleReturnReward:
    """Baseline: Simple returns only."""
    
    def compute(self, portfolio_return: float, **kwargs) -> float:
        return portfolio_return


class SharpeReward:
    """Sharpe-optimized reward."""
    
    def __init__(self, lookback: int = 20):
        self.lookback = lookback
        self.returns_history = []
    
    def compute(self, portfolio_return: float, **kwargs) -> float:
        self.returns_history.append(portfolio_return)
        
        if len(self.returns_history) < self.lookback:
            return portfolio_return
        
        recent = np.array(self.returns_history[-self.lookback:])
        mean_ret = np.mean(recent)
        std_ret = np.std(recent)
        
        if std_ret > 1e-8:
            return (mean_ret / std_ret) * np.sqrt(252)
        return mean_ret
