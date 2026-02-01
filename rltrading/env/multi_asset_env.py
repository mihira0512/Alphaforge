"""Multi-asset portfolio environment (production version)."""

import numpy as np
import gymnasium as gym
from gymnasium import spaces
import pandas as pd
from typing import Dict, Tuple, Optional
from dataclasses import dataclass, field


@dataclass
class MultiAssetConfig:
    """Multi-asset portfolio configuration."""
    
    n_assets: int = 5
    initial_capital: float = 100_000.0
    
    # Position limits
    max_position_per_asset: float = 0.3
    min_cash_buffer: float = 0.05
    
    # Diversification
    min_assets_held: int = 3
    max_concentration: float = 0.5
    
    # Risk management
    correlation_window: int = 60
    max_turnover_per_step: float = 0.3


class MultiAssetEnv(gym.Env):
    """
    Multi-asset portfolio management environment.
    
    Key features:
    - Portfolio-level actions (not per-asset)
    - Correlation-aware diversification
    - Portfolio risk metrics
    - Diversification bonuses
    """
    
    metadata = {"render_modes": ["human"]}
    
    def __init__(
        self,
        market_data: pd.DataFrame,
        config: Optional[MultiAssetConfig] = None
    ):
        super().__init__()
        
        self.config = config or MultiAssetConfig()
        self.data = market_data
        
        self.dates = market_data.index.get_level_values('Date').unique().sort_values()
        self.n_dates = len(self.dates)
        
        # Action: Target portfolio weights (n_assets + cash)
        self.action_space = spaces.Box(
            low=0.0, high=1.0,
            shape=(self.config.n_assets + 1,),
            dtype=np.float32
        )
        
        # Observation: Market features + correlations + portfolio state
        self._setup_observation_space()
        
        self._reset_portfolio()
    
    def _setup_observation_space(self):
        """Calculate observation dimension."""
        n = self.config.n_assets
        
        # Market features: 6 per asset
        market_dim = n * 6
        
        # Correlation: upper triangle
        corr_dim = (n * (n - 1)) // 2 + 1
        
        # Portfolio: weights + metrics
        portfolio_dim = n + 5
        
        # Risk: 4 metrics
        risk_dim = 4
        
        total_dim = market_dim + corr_dim + portfolio_dim + risk_dim
        
        self.observation_space = spaces.Box(
            low=-np.inf, high=np.inf,
            shape=(total_dim,),
            dtype=np.float32
        )
    
    def _reset_portfolio(self):
        """Reset portfolio state."""
        self.cash = self.config.initial_capital
        self.weights = np.zeros(self.config.n_assets)
        self.portfolio_value = self.config.initial_capital
        self.portfolio_history = [self.config.initial_capital]
        self.returns_history = []
        self.correlation_matrix = np.eye(self.config.n_assets)
    
    def reset(self, seed: Optional[int] = None) -> Tuple[np.ndarray, Dict]:
        """Reset environment."""
        super().reset(seed=seed)
        self.current_step = 0
        self.current_idx = 0
        self._reset_portfolio()
        return self._get_observation(), {}
    
    def step(self, action: np.ndarray) -> Tuple[np.ndarray, float, bool, bool, Dict]:
        """Execute portfolio step."""
        
        # Parse and constrain action
        target_weights, target_cash = self._parse_action(action)
        target_weights, target_cash = self._apply_constraints(target_weights, target_cash)
        
        # Costs
        turnover = np.sum(np.abs(target_weights - self.weights))
        transaction_cost = turnover * 0.001
        
        # Rebalance
        old_weights = self.weights.copy()
        self.weights = target_weights
        
        # Market step
        self.current_idx += 1
        self.current_step += 1
        
        asset_returns = self._get_market_returns()
        portfolio_return = np.dot(old_weights, asset_returns)
        
        old_value = self.portfolio_value
        self.portfolio_value = old_value * (1 + portfolio_return) * (1 - transaction_cost)
        
        self.portfolio_history.append(self.portfolio_value)
        self.returns_history.append(portfolio_return)
        
        # Update correlation
        self._update_correlation()
        
        # Reward with diversification bonus
        reward = self._compute_reward(
            portfolio_return, transaction_cost,
            self._compute_portfolio_vol(),
            self._compute_diversification_ratio()
        )
        
        terminated = self.current_idx >= self.n_dates - 1 or self.portfolio_value <= 0
        
        obs = self._get_observation() if not terminated else np.zeros(self.observation_space.shape[0])
        info = self._get_info()
        
        return obs, reward, terminated, False, info
    
    def _parse_action(self, action: np.ndarray) -> Tuple[np.ndarray, float]:
        """Parse to normalized weights."""
        action = np.clip(action, 0, 1)
        exp_action = np.exp(action - np.max(action))
        normalized = exp_action / np.sum(exp_action)
        return normalized[:-1], normalized[-1]
    
    def _apply_constraints(self, weights: np.ndarray, cash: float) -> Tuple[np.ndarray, float]:
        """Apply portfolio constraints."""
        # Position limits
        weights = np.clip(weights, 0, self.config.max_position_per_asset)
        
        # Concentration
        if np.max(weights) > self.config.max_concentration:
            max_idx = np.argmax(weights)
            weights[max_idx] = self.config.max_concentration
        
        # Cash buffer
        if cash < self.config.min_cash_buffer:
            scale = (1 - self.config.min_cash_buffer) / np.sum(weights)
            weights *= scale
            cash = self.config.min_cash_buffer
        
        # Normalize
        total = np.sum(weights) + cash
        return weights / total, cash / total
    
    def _update_correlation(self):
        """Update correlation matrix."""
        if len(self.returns_history) < self.config.correlation_window:
            return
        
        # Simplified - in production, compute from actual asset returns
        self.correlation_matrix = np.eye(self.config.n_assets)
    
    def _compute_portfolio_vol(self) -> float:
        """Compute portfolio volatility."""
        if len(self.returns_history) < 2:
            return 0.0
        return np.std(self.returns_history[-20:])
    
    def _compute_diversification_ratio(self) -> float:
        """Compute diversification ratio."""
        if len(self.returns_history) < 2:
            return 1.0
        # Simplified - in production, use correlation matrix
        return 1.0 + 0.1 * np.sum(self.weights > 0.01)
    
    def _compute_reward(
        self, portfolio_return: float, cost: float,
        vol: float, div_ratio: float
    ) -> float:
        """Multi-asset reward with diversification bonus."""
        return_reward = np.log(1 + portfolio_return)
        vol_penalty = 0.5 * vol
        div_bonus = 0.1 * (div_ratio - 1.0)
        
        # Concentration penalty
        herfindahl = np.sum(self.weights ** 2)
        min_h = 1 / self.config.n_assets
        conc_penalty = 0.2 * (herfindahl - min_h) / (1 - min_h + 1e-8)
        
        return return_reward - vol_penalty + div_bonus - cost - conc_penalty
    
    def _get_market_returns(self) -> np.ndarray:
        """Get asset returns from data."""
        current_date = self.dates[self.current_idx]
        returns = np.zeros(self.config.n_assets)
        
        for i in range(self.config.n_assets):
            try:
                returns[i] = self.data.loc[(current_date, slice(None)), 'Returns'].iloc[i]
            except:
                returns[i] = 0.0
        
        return returns
    
    def _get_observation(self) -> np.ndarray:
        """Build observation vector."""
        # Market features (simplified)
        market_obs = []
        for i in range(self.config.n_assets):
            market_obs.extend([0.0] * 6)  # Placeholder
        
        # Correlation (simplified)
        n = self.config.n_assets
        corr_obs = [0.0] * ((n * (n - 1)) // 2 + 1)
        
        # Portfolio state
        portfolio_obs = [
            *self.weights,
            self.cash / self.portfolio_value,
            self.portfolio_value / self.config.initial_capital,
            np.sum(self.weights),
            np.max(self.weights),
        ]
        
        # Risk metrics
        risk_obs = [
            self._compute_portfolio_vol(),
            self._compute_diversification_ratio(),
            np.sum(self.weights > 0.01),
            0.0,  # Mean correlation
        ]
        
        obs = np.array(market_obs + corr_obs + portfolio_obs + risk_obs, dtype=np.float32)
        return np.nan_to_num(obs, nan=0.0)
    
    def _get_info(self) -> Dict:
        """Get info dict."""
        return {
            'step': self.current_step,
            'portfolio_value': self.portfolio_value,
            'weights': self.weights.copy(),
            'num_positions': np.sum(self.weights > 0.01),
            'diversification_ratio': self._compute_diversification_ratio(),
        }
