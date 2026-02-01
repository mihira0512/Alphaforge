"""
Production Trading Environment

Vectorized Gymnasium environment with:
- Continuous/discrete action spaces
- Explicit transaction costs
- Risk-aware state representation
- Type-safe configuration
"""

import gymnasium as gym
from gymnasium import spaces
import numpy as np
import pandas as pd
from typing import Optional, Dict, Tuple, Literal
from dataclasses import dataclass
from enum import IntEnum


# ============================================================================
# Configuration
# ============================================================================

@dataclass
class TradingEnvConfig:
    """Environment configuration with sensible defaults."""
    
    # Asset universe
    n_assets: int = 3
    initial_capital: float = 100_000.0
    
    # Episode settings
    max_steps: int = 252  # Trading days
    
    # Action space
    action_mode: Literal["continuous", "discrete"] = "continuous"
    discrete_actions: int = 11  # -100% to +100% in 20% increments
    
    # Transaction costs
    commission_pct: float = 0.001  # 10 bps
    slippage_pct: float = 0.0005   # 5 bps
    
    # Risk limits
    max_position_size: float = 0.5  # Max 50% per asset
    max_leverage: float = 1.0
    
    # State features
    include_technical_indicators: bool = True
    lookback_window: int = 1
    volatility_window: int = 20


class DiscreteAction(IntEnum):
    """Discrete action mapping."""
    SELL_100 = 0
    SELL_80 = 1
    SELL_60 = 2
    SELL_40 = 3
    SELL_20 = 4
    HOLD = 5
    BUY_20 = 6
    BUY_40 = 7
    BUY_60 = 8
    BUY_80 = 9
    BUY_100 = 10


def discrete_action_to_weight(action: int, n_levels: int = 11) -> float:
    """Convert discrete action index to weight change."""
    return (action - (n_levels // 2)) / (n_levels // 2)


# ============================================================================
# Main Environment
# ============================================================================

class TradingEnv(gym.Env):
    """
    Vectorized trading environment for RL.
    
    State: Market features + portfolio state + risk metrics
    Action: Target portfolio weights (continuous) or buy/sell signals (discrete)
    Reward: Customizable via reward function
    """
    
    metadata = {"render_modes": ["human"]}
    
    def __init__(
        self,
        market_data: pd.DataFrame,
        config: Optional[TradingEnvConfig] = None,
        mode: Literal["train", "val", "test"] = "train",
        reward_function: Optional[any] = None
    ):
        super().__init__()
        
        self.config = config or TradingEnvConfig()
        self.mode = mode
        self.data = market_data
        self.reward_fn = reward_function
        
        # Validate data
        self.dates = market_data.index.get_level_values('Date').unique().sort_values()
        self.n_dates = len(self.dates)
        
        # Define spaces
        self._setup_action_space()
        self._setup_observation_space()
        
        # Initialize portfolio
        self._reset_portfolio()
    
    def _setup_action_space(self):
        """Define action space based on mode."""
        if self.config.action_mode == "continuous":
            # Target weights for N assets + cash (softmax normalized)
            self.action_space = spaces.Box(
                low=0.0, high=1.0,
                shape=(self.config.n_assets + 1,),
                dtype=np.float32
            )
        else:  # discrete
            # Buy/sell/hold per asset
            self.action_space = spaces.MultiDiscrete(
                [self.config.discrete_actions] * self.config.n_assets
            )
    
    def _setup_observation_space(self):
        """Calculate observation dimension."""
        n = self.config.n_assets
        
        # Market features per asset
        market_feats = 4  # price, return, vol, volume
        if self.config.include_technical_indicators:
            market_feats += 2  # RSI, MACD
        
        market_dim = n * market_feats * self.config.lookback_window
        
        # Portfolio features
        portfolio_dim = n + 9  # weights + 9 portfolio metrics
        
        total_dim = market_dim + portfolio_dim
        
        self.observation_space = spaces.Box(
            low=-np.inf, high=np.inf,
            shape=(total_dim,),
            dtype=np.float32
        )
    
    def _reset_portfolio(self):
        """Reset to initial state."""
        self.cash = self.config.initial_capital
        self.weights = np.zeros(self.config.n_assets)
        self.portfolio_value = self.config.initial_capital
        self.portfolio_history = [self.config.initial_capital]
        self.returns_history = []
        self.max_value = self.config.initial_capital
        
        # Risk metrics
        self.portfolio_vol = 0.0
        self.sharpe = 0.0
        self.max_dd = 0.0
    
    def reset(
        self,
        seed: Optional[int] = None,
        options: Optional[Dict] = None
    ) -> Tuple[np.ndarray, Dict]:
        """Reset environment."""
        super().reset(seed=seed)
        
        # Sample episode start (random for train, fixed for val/test)
        if self.mode == "train":
            max_start = self.n_dates - self.config.max_steps - self.config.lookback_window
            self.episode_start = self.np_random.integers(0, max(1, max_start))
        else:
            self.episode_start = 0
        
        self.current_step = 0
        self.current_idx = self.episode_start
        
        self._reset_portfolio()
        
        obs = self._get_observation()
        info = self._get_info()
        
        return obs, info
    
    def step(
        self,
        action: np.ndarray
    ) -> Tuple[np.ndarray, float, bool, bool, Dict]:
        """Execute one trading step."""
        
        # 1. Parse action → target weights
        target_weights, target_cash = self._parse_action(action)
        
        # 2. Compute costs
        transaction_cost, slippage_cost = self._compute_costs(
            self.weights, target_weights
        )
        
        # 3. Rebalance
        old_weights = self.weights.copy()
        old_value = self.portfolio_value
        self._rebalance_portfolio(target_weights, target_cash, transaction_cost)
        
        # 4. Apply market returns
        self.current_idx += 1
        self.current_step += 1
        
        asset_returns = self._get_market_returns()
        portfolio_return = np.dot(old_weights, asset_returns)
        
        self.portfolio_value = old_value * (1 + portfolio_return)
        self.portfolio_history.append(self.portfolio_value)
        self.returns_history.append(portfolio_return)
        
        # 5. Update risk metrics
        self._update_risk_metrics()
        
        # 6. Compute reward
        if self.reward_fn:
            reward = self.reward_fn.compute(
                portfolio_return=portfolio_return,
                portfolio_value=self.portfolio_value,
                prev_value=old_value,
                weights=self.weights,
                prev_weights=old_weights,
                state_info=self._get_state_info()
            )
        else:
            # Default: log return minus costs
            reward = np.log(1 + portfolio_return) - (transaction_cost + slippage_cost)
        
        # 7. Check termination
        terminated = (
            self.current_step >= self.config.max_steps or
            self.current_idx >= self.n_dates - 1 or
            self.portfolio_value <= 0
        )
        
        obs = self._get_observation() if not terminated else np.zeros(self.observation_space.shape[0])
        info = self._get_info()
        
        return obs, float(reward), terminated, False, info
    
    def _parse_action(self, action: np.ndarray) -> Tuple[np.ndarray, float]:
        """Parse action to (asset_weights, cash_fraction)."""
        if self.config.action_mode == "continuous":
            # Softmax normalization
            action = np.clip(action, 0, 1)
            exp_action = np.exp(action - np.max(action))
            normalized = exp_action / np.sum(exp_action)
            
            asset_weights = normalized[:-1]
            cash_fraction = normalized[-1]
        else:  # discrete
            weight_deltas = np.array([
                discrete_action_to_weight(a, self.config.discrete_actions)
                for a in action
            ])
            new_weights = np.clip(self.weights + weight_deltas, 0, 1)
            total = np.sum(new_weights)
            asset_weights = new_weights / (total + 1e-8) if total > 0 else np.zeros(self.config.n_assets)
            cash_fraction = max(0, 1 - np.sum(asset_weights))
        
        # Apply limits
        asset_weights = np.clip(asset_weights, 0, self.config.max_position_size)
        
        # Renormalize
        total = np.sum(asset_weights) + cash_fraction
        asset_weights = asset_weights / total
        cash_fraction = cash_fraction / total
        
        return asset_weights, cash_fraction
    
    def _compute_costs(
        self,
        current_weights: np.ndarray,
        target_weights: np.ndarray
    ) -> Tuple[float, float]:
        """Compute transaction costs."""
        turnover = np.sum(np.abs(target_weights - current_weights))
        commission = turnover * self.config.commission_pct
        slippage = turnover * self.config.slippage_pct
        return commission, slippage
    
    def _rebalance_portfolio(
        self,
        target_weights: np.ndarray,
        target_cash: float,
        total_cost: float
    ):
        """Execute rebalancing."""
        self.weights = target_weights.copy()
        self.portfolio_value *= (1 - total_cost)
        self.cash = self.portfolio_value * target_cash
    
    def _get_market_returns(self) -> np.ndarray:
        """Get current asset returns."""
        current_date = self.dates[self.current_idx]
        returns = np.zeros(self.config.n_assets)
        
        for i in range(self.config.n_assets):
            try:
                returns[i] = self.data.loc[(current_date, slice(None)), 'Returns'].iloc[i]
            except:
                returns[i] = 0.0
        
        return returns
    
    def _update_risk_metrics(self):
        """Update portfolio risk metrics."""
        if len(self.returns_history) < 2:
            return
        
        returns = np.array(self.returns_history)
        
        # Volatility (rolling)
        window = min(self.config.volatility_window, len(returns))
        self.portfolio_vol = np.std(returns[-window:])
        
        # Sharpe (annualized)
        if self.portfolio_vol > 0:
            self.sharpe = (np.mean(returns) / self.portfolio_vol) * np.sqrt(252)
        
        # Max drawdown
        values = np.array(self.portfolio_history)
        running_max = np.maximum.accumulate(values)
        drawdown = (values - running_max) / running_max
        self.max_dd = np.min(drawdown)
        
        self.max_value = max(self.max_value, self.portfolio_value)
    
    def _get_observation(self) -> np.ndarray:
        """Build observation vector."""
        current_date = self.dates[self.current_idx]
        
        # Market features
        market_obs = []
        for i in range(self.config.n_assets):
            try:
                asset = self.data.loc[(current_date, slice(None)), :].iloc[i]
                feats = [
                    asset.get('Close_Normalized', 0),
                    asset.get('Returns', 0),
                    asset.get('Rolling_Std', 0),
                    asset.get('Volume', 0),
                ]
                if self.config.include_technical_indicators:
                    feats.extend([
                        asset.get('RSI', 50) / 100,
                        asset.get('MACD', 0),
                    ])
                market_obs.extend(feats)
            except:
                n_feats = 4 + (2 if self.config.include_technical_indicators else 0)
                market_obs.extend([0.0] * n_feats)
        
        # Portfolio state
        exposure = np.sum(np.abs(self.weights))
        portfolio_obs = [
            *self.weights,
            self.cash / self.portfolio_value,
            self.portfolio_value / self.config.initial_capital,
            (self.portfolio_value - self.config.initial_capital) / self.config.initial_capital,
            self.portfolio_vol,
            self.sharpe,
            self.max_dd,
            min(exposure, 10.0),
            exposure,
        ]
        
        obs = np.array(market_obs + portfolio_obs, dtype=np.float32)
        return np.nan_to_num(obs, nan=0.0, posinf=1.0, neginf=-1.0)
    
    def _get_state_info(self) -> Dict:
        """Get state info for reward function."""
        return {
            'rolling_volatility': self.portfolio_vol,
            'current_drawdown': self.max_dd,
            'value_at_risk': abs(np.percentile(self.returns_history[-20:], 5)) if len(self.returns_history) >= 20 else 0.0,
            'leverage': np.sum(np.abs(self.weights)) / max(self.cash / self.portfolio_value, 1e-8),
            'sharpe_ratio': self.sharpe,
            'total_return': (self.portfolio_value - self.config.initial_capital) / self.config.initial_capital,
        }
    
    def _get_info(self) -> Dict:
        """Get info dict."""
        exposure = np.sum(np.abs(self.weights))
        return {
            'step': self.current_step,
            'portfolio_value': self.portfolio_value,
            'weights': self.weights.copy(),
            'total_return': (self.portfolio_value - self.config.initial_capital) / self.config.initial_capital,
            'sharpe_ratio': self.sharpe,
            'volatility': self.portfolio_vol,
            'max_drawdown': self.max_dd,
            'exposure': exposure,
        }
