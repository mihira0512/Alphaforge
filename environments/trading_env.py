"""
Trading Environment - Gymnasium Implementation

Implements a fully-functional trading environment as a Gymnasium Env.

MDP Formulation:
- State: Market features + portfolio state
- Action: Target portfolio weights (continuous)
- Reward: Configurable (baseline, volatility-penalized, etc.)
- Transition: Deterministic given market evolution

Key Features:
- Continuous action space (portfolio weights)
- Transaction cost modeling
- Multiple reward formulations
- Episode-based training
- Comprehensive info dict for logging
"""

import gymnasium as gym
from gymnasium import spaces
import numpy as np
import pandas as pd
from typing import Optional, Dict, Tuple, Any
import warnings

from .reward_functions import create_reward_function, RewardFunction
from config.env_config import EnvironmentConfig


class TradingEnvironment(gym.Env):
    """
    Gym-style trading environment for portfolio management.
    
    Observation Space:
        Box of shape (n_features,) containing:
        - Normalized market features (prices, returns, volatility, technical indicators)
        - Portfolio state (current weights, cash fraction, portfolio value)
        
    Action Space:
        Box of shape (n_assets + 1,) in [0, 1] representing:
        - Target weight for each asset
        - Cash fraction
        - Constrained to sum to 1 via softmax normalization
        
    Reward:
        Configurable via reward_function parameter
    """
    
    metadata = {"render_modes": ["human"]}
    
    def __init__(
        self,
        data: pd.DataFrame,
        config: EnvironmentConfig,
        mode: str = "train"
    ):
        """
        Args:
            data: Preprocessed DataFrame with market data
            config: Environment configuration
            mode: "train", "val", or "test" (affects episode sampling)
        """
        super().__init__()
        
        self.config = config
        self.mode = mode
        
        # Store data
        self.data = data.copy()
        if isinstance(self.data.index, pd.MultiIndex):
            self.dates = self.data.index.get_level_values('Date').unique().sort_values()
        else:
            self.dates = self.data.index.unique().sort_values()
        
        self.n_assets = config.n_assets
        
        # Extract feature columns (everything except metadata)
        self.feature_cols = self._get_feature_columns()
        self.n_features = len(self.feature_cols)
        
        # Portfolio state dimensions
        self.n_portfolio_features = self.n_assets + 2  # weights + cash + value_ratio
        self.total_features = self.n_features * self.n_assets + self.n_portfolio_features
        
        # Define spaces
        self.observation_space = spaces.Box(
            low=-np.inf,
            high=np.inf,
            shape=(self.total_features,),
            dtype=np.float32
        )
        
        # Action space: portfolio weights (will be normalized to sum to 1)
        self.action_space = spaces.Box(
            low=0.0,
            high=1.0,
            shape=(self.n_assets + 1,),  # n_assets + cash
            dtype=np.float32
        )
        
        # Initialize reward function
        self.reward_function = create_reward_function(
            reward_type=config.reward_type,
            penalty_coef=config.risk_penalty_coef,
            alpha=config.cvar_alpha if config.reward_type == "cvar" else 0.05,
            lookback=config.cvar_lookback if config.reward_type == "cvar" else 20
        )
        
        # Episode state
        self.current_step = 0
        self.current_date_idx = 0
        self.episode_start_idx = 0
        
        # Portfolio state
        self.initial_capital = config.initial_capital
        self.portfolio_value = config.initial_capital
        self.portfolio_weights = np.zeros(self.n_assets)  # Initially all cash
        self.cash_fraction = 1.0
        
        # Tracking for rewards and statistics
        self.portfolio_history = [self.initial_capital]
        self.returns_history = []
        self.max_portfolio_value = self.initial_capital
        
        print(f"Trading Environment initialized:")
        print(f"  Mode: {mode}")
        print(f"  Assets: {config.n_assets}")
        print(f"  Observation dim: {self.total_features}")
        print(f"  Action dim: {self.n_assets + 1}")
        print(f"  Reward function: {self.reward_function.get_name()}")
        
    def _get_feature_columns(self) -> list:
        """Extract feature column names from data."""
        # Get all columns for first ticker
        if isinstance(self.data.index, pd.MultiIndex):
            first_ticker_data = self.data.xs(
                self.config.tickers[0],
                level='Ticker'
            )
            return list(first_ticker_data.columns)
        else:
            return list(self.data.columns)
    
    def reset(
        self,
        seed: Optional[int] = None,
        options: Optional[Dict] = None
    ) -> Tuple[np.ndarray, Dict]:
        """
        Reset environment to start of a new episode.
        
        Returns:
            Tuple of (initial_observation, info_dict)
        """
        super().reset(seed=seed)
        
        # Sample episode start date
        if self.mode == "train":
            # Random start date (with enough room for full episode)
            max_start_idx = len(self.dates) - self.config.episode_length - 1
            if max_start_idx < 0:
                raise ValueError("Not enough data for even one episode")
            self.episode_start_idx = self.np_random.integers(0, max_start_idx + 1)
        else:
            # Fixed start for validation/test (deterministic)
            self.episode_start_idx = 0
        
        self.current_date_idx = self.episode_start_idx
        self.current_step = 0
        
        # Reset portfolio
        self.portfolio_value = self.initial_capital
        self.portfolio_weights = np.zeros(self.n_assets)
        self.cash_fraction = 1.0
        self.portfolio_history = [self.initial_capital]
        self.returns_history = []
        self.max_portfolio_value = self.initial_capital
        
        # Get initial observation
        obs = self._get_observation()
        info = self._get_info()
        
        return obs, info
    
    def step(
        self,
        action: np.ndarray
    ) -> Tuple[np.ndarray, float, bool, bool, Dict]:
        """
        Execute one time step.
        
        Args:
            action: Portfolio weights (will be normalized)
            
        Returns:
            Tuple of (observation, reward, terminated, truncated, info)
        """
        # Normalize action to valid portfolio weights
        target_weights, target_cash = self._process_action(action)
        
        # Compute portfolio rebalancing
        transaction_cost = self._compute_transaction_cost(
            current_weights=self.portfolio_weights,
            current_cash=self.cash_fraction,
            target_weights=target_weights,
            target_cash=target_cash
        )
        
        # Update portfolio weights
        old_weights = self.portfolio_weights.copy()
        self.portfolio_weights = target_weights.copy()
        self.cash_fraction = target_cash
        
        # Move to next time step
        self.current_date_idx += 1
        self.current_step += 1
        
        # Get market returns for next period
        asset_returns = self._get_asset_returns()
        
        # Compute portfolio return
        # Portfolio return = weighted sum of asset returns (cash earns 0)
        portfolio_return_pct = np.dot(old_weights, asset_returns)
        
        # Update portfolio value
        old_value = self.portfolio_value
        self.portfolio_value = old_value * (1 + portfolio_return_pct) * (1 - transaction_cost)
        
        # Track history
        portfolio_log_return = np.log(self.portfolio_value / old_value)
        self.portfolio_history.append(self.portfolio_value)
        self.returns_history.append(portfolio_return_pct)
        
        # Update max portfolio value for drawdown computation
        self.max_portfolio_value = max(self.max_portfolio_value, self.portfolio_value)
        
        # Compute reward
        state_info = self._get_state_info_for_reward()
        reward = self.reward_function.compute(
            portfolio_return=portfolio_log_return,
            portfolio_value=self.portfolio_value,
            transaction_cost=transaction_cost,
            state_info=state_info
        )
        
        # Check termination
        terminated = (
            self.current_step >= self.config.episode_length or
            self.current_date_idx >= len(self.dates) - 1 or
            self.portfolio_value <= 0
        )
        truncated = False  # We don't use truncation
        
        # Get next observation
        obs = self._get_observation() if not terminated else np.zeros(self.total_features)
        info = self._get_info()
        
        return obs, float(reward), terminated, truncated, info
    
    def _process_action(self, action: np.ndarray) -> Tuple[np.ndarray, float]:
        """
        Process raw action into valid portfolio weights.
        
        Uses softmax to ensure weights sum to 1 and are non-negative.
        
        Returns:
            Tuple of (asset_weights, cash_fraction)
        """
        action = np.clip(action, 0, 1)  # Ensure [0, 1]
        
        # Softmax normalization
        exp_action = np.exp(action - np.max(action))  # Numerical stability
        normalized = exp_action / np.sum(exp_action)
        
        # Split into asset weights and cash
        asset_weights = normalized[:-1]
        cash_fraction = normalized[-1]
        
        return asset_weights, cash_fraction
    
    def _compute_transaction_cost(
        self,
        current_weights: np.ndarray,
        current_cash: float,
        target_weights: np.ndarray,
        target_cash: float
    ) -> float:
        """
        Compute transaction cost as proportion of portfolio value.
        
        Cost = κ * Σ|Δw_i|
        
        where κ is the cost coefficient and Δw is weight change.
        """
        # Combine asset weights and cash
        current_allocation = np.append(current_weights, current_cash)
        target_allocation = np.append(target_weights, target_cash)
        
        # L1 norm of changes
        turnover = np.sum(np.abs(target_allocation - current_allocation))
        
        cost = self.config.total_transaction_cost * turnover
        
        return cost
    
    def _get_asset_returns(self) -> np.ndarray:
        """
        Get asset returns for current time step.
        
        Returns:
            Array of shape (n_assets,) with percentage returns
        """
        current_date = self.dates[self.current_date_idx]
        
        returns = np.zeros(self.n_assets)
        
        for i, ticker in enumerate(self.config.tickers):
            if isinstance(self.data.index, pd.MultiIndex):
                ticker_data = self.data.xs(ticker, level='Ticker')
                if current_date in ticker_data.index:
                    returns[i] = ticker_data.loc[current_date, 'Returns']
            else:
                if current_date in self.data.index:
                    # Assume single asset
                    returns[i] = self.data.loc[current_date, 'Returns']
        
        return returns
    
    def _get_observation(self) -> np.ndarray:
        """
        Construct observation vector.
        
        Observation = [market_features, portfolio_state]
        
        Market features: normalized prices, returns, technical indicators for each asset
        Portfolio state: current weights, cash, portfolio value ratio
        """
        current_date = self.dates[self.current_date_idx]
        
        # Extract market features for all assets
        market_features = []
        
        for ticker in self.config.tickers:
            if isinstance(self.data.index, pd.MultiIndex):
                ticker_data = self.data.xs(ticker, level='Ticker')
                if current_date in ticker_data.index:
                    features = ticker_data.loc[current_date, self.feature_cols].values
                    market_features.append(features)
                else:
                    # Missing data: use zeros
                    market_features.append(np.zeros(len(self.feature_cols)))
            else:
                if current_date in self.data.index:
                    features = self.data.loc[current_date, self.feature_cols].values
                    market_features.append(features)
                else:
                    market_features.append(np.zeros(len(self.feature_cols)))
        
        market_features = np.concatenate(market_features)
        
        # Portfolio state
        value_ratio = self.portfolio_value / self.initial_capital
        portfolio_state = np.concatenate([
            self.portfolio_weights,
            [self.cash_fraction],
            [value_ratio]
        ])
        
        # Combine
        obs = np.concatenate([market_features, portfolio_state])
        
        # Handle NaNs
        obs = np.nan_to_num(obs, nan=0.0, posinf=1.0, neginf=-1.0)
        
        return obs.astype(np.float32)
    
    def _get_state_info_for_reward(self) -> Dict:
        """
        Get state information needed for reward computation.
        
        Returns dict with:
        - rolling_volatility: Rolling std of returns
        - current_drawdown: Current drawdown percentage
        - recent_returns: Recent return history for CVaR
        """
        info = {}
        
        # Rolling volatility
        if len(self.returns_history) >= self.config.lookback_window:
            recent = np.array(self.returns_history[-self.config.lookback_window:])
            info['rolling_volatility'] = np.std(recent)
        else:
            info['rolling_volatility'] = 0.0
        
        # Current drawdown
        if self.max_portfolio_value > 0:
            drawdown = (self.portfolio_value - self.max_portfolio_value) / self.max_portfolio_value
            info['current_drawdown'] = drawdown
        else:
            info['current_drawdown'] = 0.0
        
        # Recent returns for CVaR
        info['recent_returns'] = np.array(self.returns_history)
        
        return info
    
    def _get_info(self) -> Dict[str, Any]:
        """
        Get info dict for logging and analysis.
        
        Returns comprehensive information about current state.
        """
        info = {
            'step': self.current_step,
            'date': str(self.dates[self.current_date_idx]),
            'portfolio_value': self.portfolio_value,
            'portfolio_weights': self.portfolio_weights.copy(),
            'cash_fraction': self.cash_fraction,
            'total_return': (self.portfolio_value - self.initial_capital) / self.initial_capital,
        }
        
        # Add performance metrics if we have enough history
        if len(self.returns_history) > 1:
            returns_array = np.array(self.returns_history)
            info['sharpe_ratio'] = self._compute_sharpe(returns_array)
            info['volatility'] = np.std(returns_array)
            info['max_drawdown'] = self._compute_max_drawdown()
        
        return info
    
    def _compute_sharpe(self, returns: np.ndarray, annualize: bool = True) -> float:
        """Compute Sharpe ratio from returns."""
        if len(returns) < 2:
            return 0.0
        
        mean_return = np.mean(returns)
        std_return = np.std(returns)
        
        if std_return == 0:
            return 0.0
        
        sharpe = mean_return / std_return
        
        if annualize:
            sharpe *= np.sqrt(252)  # Annualize assuming daily returns
        
        return sharpe
    
    def _compute_max_drawdown(self) -> float:
        """Compute maximum drawdown from portfolio history."""
        if len(self.portfolio_history) < 2:
            return 0.0
        
        values = np.array(self.portfolio_history)
        running_max = np.maximum.accumulate(values)
        drawdown = (values - running_max) / running_max
        
        return np.min(drawdown)
    
    def render(self, mode='human'):
        """Render environment state (optional)."""
        if mode == 'human':
            print(f"\nStep: {self.current_step}")
            print(f"Date: {self.dates[self.current_date_idx]}")
            print(f"Portfolio Value: ${self.portfolio_value:,.2f}")
            print(f"Return: {(self.portfolio_value/self.initial_capital - 1)*100:.2f}%")
            print(f"Weights: {self.portfolio_weights}")
            print(f"Cash: {self.cash_fraction:.2%}")
