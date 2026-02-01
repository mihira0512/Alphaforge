"""
Multi-Asset Portfolio Trading System

Key Differences from Single-Asset:
1. Portfolio-level actions (not per-asset decisions)
2. Capital allocation across assets
3. Correlation-aware diversification
4. Position limits and constraints
5. Portfolio risk metrics (not asset risk)
"""

import numpy as np
import gymnasium as gym
from gymnasium import spaces
from typing import Dict, List, Tuple, Optional
from dataclasses import dataclass
import pandas as pd


# ============================================================================
# Configuration
# ============================================================================

@dataclass
class MultiAssetConfig:
    """Multi-asset portfolio configuration."""
    
    # Asset universe
    n_assets: int = 5
    asset_names: List[str] = None
    
    # Capital allocation
    initial_capital: float = 100_000.0
    
    # Position limits (critical for multi-asset)
    max_position_per_asset: float = 0.3  # Max 30% per asset
    min_position_per_asset: float = 0.0  # No shorting by default
    max_total_exposure: float = 1.0      # Max 100% invested
    min_cash_buffer: float = 0.05        # Keep 5% cash minimum
    
    # Diversification constraints
    max_concentration: float = 0.5       # Max 50% in any asset
    min_assets_held: int = 3             # Hold at least 3 assets
    
    # Correlation awareness
    correlation_window: int = 60         # 60-day correlation
    correlation_threshold: float = 0.7   # High correlation alert
    
    # Rebalancing
    rebalance_threshold: float = 0.05    # 5% drift triggers rebalance
    max_turnover_per_step: float = 0.3   # Max 30% portfolio turnover


# ============================================================================
# Multi-Asset Trading Environment
# ============================================================================

class MultiAssetPortfolioEnv(gym.Env):
    """
    Multi-asset portfolio management environment.
    
    Key Differences from Single-Asset:
    ====================================
    
    1. ACTION SPACE:
       Single-asset: [position_size] or [buy/sell/hold]
       Multi-asset: [w_1, w_2, ..., w_n, cash] (portfolio weights)
    
    2. STATE SPACE:
       Single-asset: [price, indicators] (1 asset)
       Multi-asset: [prices, indicators, correlations, portfolio_state] (n assets)
    
    3. REWARD:
       Single-asset: Individual asset return
       Multi-asset: Portfolio return (weighted avg) + diversification bonus
    
    4. CONSTRAINTS:
       Single-asset: Position size limits
       Multi-asset: Position limits + diversification + exposure + correlation
    
    5. RISK MANAGEMENT:
       Single-asset: Volatility of one asset
       Multi-asset: Portfolio volatility (considers correlations)
    """
    
    def __init__(
        self,
        market_data: pd.DataFrame,
        config: MultiAssetConfig
    ):
        super().__init__()
        
        self.config = config
        self.data = market_data
        
        # Extract dates
        self.dates = market_data.index.get_level_values('Date').unique()
        self.n_dates = len(self.dates)
        
        # Action space: Target portfolio weights
        # Continuous allocation across n_assets + cash
        self.action_space = spaces.Box(
            low=0.0,
            high=1.0,
            shape=(config.n_assets + 1,),  # +1 for cash
            dtype=np.float32
        )
        
        # Observation space
        self._setup_observation_space()
        
        # Portfolio state
        self._reset_portfolio()
        
        print(f"Multi-Asset Portfolio Environment Initialized:")
        print(f"  Assets: {config.n_assets}")
        print(f"  Max position per asset: {config.max_position_per_asset*100:.1f}%")
        print(f"  Min cash buffer: {config.min_cash_buffer*100:.1f}%")
        print(f"  Diversification: Min {config.min_assets_held} assets")
    
    def _setup_observation_space(self):
        """
        Multi-asset observation space.
        
        Components:
        1. Market features (per asset): n_assets × m
        2. Correlation matrix: n_assets × n_assets (upper triangle)
        3. Portfolio state: current weights, metrics
        4. Risk metrics: portfolio vol, VaR, diversification ratio
        """
        n = self.config.n_assets
        
        # Market features per asset (price, returns, vol, etc.)
        market_dim = n * 6  # 6 features per asset
        
        # Correlation structure (upper triangle + mean)
        corr_dim = (n * (n - 1)) // 2 + 1
        
        # Portfolio state (weights, cash, value, metrics)
        portfolio_dim = n + 5
        
        # Risk metrics
        risk_dim = 4
        
        total_dim = market_dim + corr_dim + portfolio_dim + risk_dim
        
        self.observation_space = spaces.Box(
            low=-np.inf,
            high=np.inf,
            shape=(total_dim,),
            dtype=np.float32
        )
    
    def _reset_portfolio(self):
        """Reset portfolio to initial state."""
        self.cash = self.config.initial_capital
        self.weights = np.zeros(self.config.n_assets)
        self.portfolio_value = self.config.initial_capital
        
        # Tracking
        self.portfolio_history = [self.config.initial_capital]
        self.weights_history = [self.weights.copy()]
        self.returns_history = []
        
        # Correlation tracking
        self.correlation_matrix = np.eye(self.config.n_assets)
    
    def reset(self, seed: Optional[int] = None) -> Tuple[np.ndarray, Dict]:
        """Reset environment."""
        super().reset(seed=seed)
        
        self.current_step = 0
        self.current_idx = 0
        
        self._reset_portfolio()
        
        obs = self._get_observation()
        info = self._get_info()
        
        return obs, info
    
    def step(self, action: np.ndarray) -> Tuple[np.ndarray, float, bool, bool, Dict]:
        """
        Execute portfolio rebalancing step.
        
        Multi-Asset Step Logic:
        =======================
        1. Parse action to target portfolio weights
        2. Apply portfolio constraints (limits, diversification)
        3. Compute transaction costs (turnover-based)
        4. Execute rebalancing
        5. Update correlation matrix
        6. Compute portfolio return (weighted by holdings)
        7. Calculate portfolio risk metrics
        8. Compute reward (return + diversification - risk)
        """
        # 1. Parse and normalize action
        target_weights, target_cash = self._parse_portfolio_action(action)
        
        # 2. Apply portfolio constraints
        target_weights, target_cash = self._apply_portfolio_constraints(
            target_weights, target_cash
        )
        
        # 3. Compute transaction costs
        turnover = np.sum(np.abs(target_weights - self.weights))
        transaction_cost = turnover * 0.001  # 10 bps per turnover
        
        # 4. Execute rebalancing
        old_weights = self.weights.copy()
        self.weights = target_weights
        self.cash = target_cash
        
        # 5. Move to next timestep
        self.current_idx += 1
        self.current_step += 1
        
        # Get market returns for all assets
        asset_returns = self._get_market_returns()
        
        # 6. Compute portfolio return (KEY DIFFERENCE FROM SINGLE-ASSET)
        portfolio_return = np.dot(old_weights, asset_returns)
        
        # Update portfolio value
        old_value = self.portfolio_value
        self.portfolio_value = old_value * (1 + portfolio_return) * (1 - transaction_cost)
        
        # Track history
        self.portfolio_history.append(self.portfolio_value)
        self.weights_history.append(self.weights.copy())
        self.returns_history.append(portfolio_return)
        
        # 7. Update correlation matrix
        self._update_correlation_matrix()
        
        # 8. Compute portfolio risk metrics
        portfolio_vol = self._compute_portfolio_volatility()
        diversification_ratio = self._compute_diversification_ratio()
        
        # 9. Compute reward (multi-asset specific)
        reward = self._compute_portfolio_reward(
            portfolio_return=portfolio_return,
            transaction_cost=transaction_cost,
            portfolio_vol=portfolio_vol,
            diversification_ratio=diversification_ratio,
        )
        
        # Check termination
        terminated = (
            self.current_idx >= self.n_dates - 1 or
            self.portfolio_value <= 0
        )
        
        obs = self._get_observation() if not terminated else np.zeros(
            self.observation_space.shape[0]
        )
        info = self._get_info()
        
        return obs, reward, terminated, False, info
    
    # ------------------------------------------------------------------------
    # Portfolio-Level Action Parsing
    # ------------------------------------------------------------------------
    
    def _parse_portfolio_action(
        self,
        action: np.ndarray
    ) -> Tuple[np.ndarray, float]:
        """
        Parse action to target portfolio weights.
        
        Single-asset: action = position_size
        Multi-asset: action = [w_1, ..., w_n, cash]
        
        Normalization: Softmax to ensure sum = 1
        """
        # Softmax normalization
        action = np.clip(action, 0, 1)
        exp_action = np.exp(action - np.max(action))
        normalized = exp_action / np.sum(exp_action)
        
        asset_weights = normalized[:-1]
        cash_fraction = normalized[-1]
        
        return asset_weights, cash_fraction
    
    # ------------------------------------------------------------------------
    # Portfolio Constraints (KEY DIFFERENCE)
    # ------------------------------------------------------------------------
    
    def _apply_portfolio_constraints(
        self,
        weights: np.ndarray,
        cash: float
    ) -> Tuple[np.ndarray, float]:
        """
        Apply multi-asset portfolio constraints.
        
        Constraints:
        1. Max position per asset
        2. Min position per asset
        3. Max total exposure
        4. Min cash buffer
        5. Diversification (min # of assets)
        6. Max concentration
        7. Max turnover per step
        """
        # 1. Clip individual positions
        weights = np.clip(
            weights,
            self.config.min_position_per_asset,
            self.config.max_position_per_asset
        )
        
        # 2. Enforce max concentration
        if np.max(weights) > self.config.max_concentration:
            # Reduce largest position
            max_idx = np.argmax(weights)
            excess = weights[max_idx] - self.config.max_concentration
            weights[max_idx] = self.config.max_concentration
            # Distribute excess to other assets
            other_indices = np.arange(len(weights)) != max_idx
            weights[other_indices] += excess / (len(weights) - 1)
        
        # 3. Enforce max total exposure
        total_exposure = np.sum(weights)
        if total_exposure > self.config.max_total_exposure:
            weights = weights / total_exposure * self.config.max_total_exposure
        
        # 4. Enforce min cash buffer
        total_invested = np.sum(weights)
        if cash < self.config.min_cash_buffer:
            # Reduce positions to free up cash
            scale = (1 - self.config.min_cash_buffer) / total_invested
            weights = weights * scale
            cash = self.config.min_cash_buffer
        
        # 5. Enforce diversification (min # of assets)
        active_positions = np.sum(weights > 0.01)
        if active_positions < self.config.min_assets_held:
            # Allocate to smallest positions
            sorted_indices = np.argsort(weights)
            for idx in sorted_indices[:self.config.min_assets_held]:
                if weights[idx] < 0.1:
                    weights[idx] = 0.1
            # Renormalize
            weights = weights / np.sum(weights) * (1 - cash)
        
        # 6. Enforce max turnover
        turnover = np.sum(np.abs(weights - self.weights))
        if turnover > self.config.max_turnover_per_step:
            # Blend with current weights
            alpha = self.config.max_turnover_per_step / turnover
            weights = alpha * weights + (1 - alpha) * self.weights
        
        # 7. Final normalization
        total = np.sum(weights) + cash
        weights = weights / total
        cash = cash / total
        
        return weights, cash
    
    # ------------------------------------------------------------------------
    # Correlation Matrix (KEY FEATURE FOR MULTI-ASSET)
    # ------------------------------------------------------------------------
    
    def _update_correlation_matrix(self):
        """
        Update correlation matrix from recent returns.
        
        Single-asset: No correlation (only 1 asset)
        Multi-asset: NxN correlation matrix (diversification metric)
        """
        window = self.config.correlation_window
        
        if len(self.returns_history) < window:
            return
        
        # Get recent returns for all assets
        recent_returns = self._get_recent_asset_returns(window)
        
        # Compute correlation matrix
        if recent_returns.shape[0] >= 2:
            self.correlation_matrix = np.corrcoef(recent_returns.T)
        
        # Handle NaNs
        self.correlation_matrix = np.nan_to_num(
            self.correlation_matrix,
            nan=0.0,
            posinf=1.0,
            neginf=-1.0
        )
    
    def _get_recent_asset_returns(self, window: int) -> np.ndarray:
        """Get recent returns for all assets."""
        # This is a simplified version - in production, fetch from data
        n_assets = self.config.n_assets
        recent_returns = np.random.randn(window, n_assets) * 0.01
        return recent_returns
    
    # ------------------------------------------------------------------------
    # Portfolio Risk Metrics (MULTI-ASSET SPECIFIC)
    # ------------------------------------------------------------------------
    
    def _compute_portfolio_volatility(self) -> float:
        """
        Compute portfolio volatility using correlation matrix.
        
        Single-asset: σ_p = σ_asset
        Multi-asset: σ_p = √(w^T Σ w)
        
        This accounts for diversification benefits!
        """
        if len(self.returns_history) < 2:
            return 0.0
        
        # Covariance matrix from correlation + individual vols
        vols = np.std(self._get_recent_asset_returns(20), axis=0)
        cov_matrix = np.outer(vols, vols) * self.correlation_matrix
        
        # Portfolio variance: w^T Σ w
        portfolio_var = self.weights @ cov_matrix @ self.weights
        portfolio_vol = np.sqrt(portfolio_var)
        
        return portfolio_vol
    
    def _compute_diversification_ratio(self) -> float:
        """
        Diversification ratio: Portfolio diversification benefit.
        
        DR = (Σ w_i σ_i) / σ_portfolio
        
        DR = 1: No diversification (perfect correlation)
        DR > 1: Diversification benefit
        """
        if len(self.returns_history) < 2:
            return 1.0
        
        vols = np.std(self._get_recent_asset_returns(20), axis=0)
        weighted_vol_sum = np.dot(self.weights, vols)
        portfolio_vol = self._compute_portfolio_volatility()
        
        if portfolio_vol > 1e-8:
            dr = weighted_vol_sum / portfolio_vol
        else:
            dr = 1.0
        
        return dr
    
    # ------------------------------------------------------------------------
    # Multi-Asset Reward Function
    # ------------------------------------------------------------------------
    
    def _compute_portfolio_reward(
        self,
        portfolio_return: float,
        transaction_cost: float,
        portfolio_vol: float,
        diversification_ratio: float,
    ) -> float:
        """
        Multi-asset reward function.
        
        Key Differences from Single-Asset:
        ===================================
        
        Single-Asset:
            reward = return - volatility_penalty
        
        Multi-Asset:
            reward = portfolio_return
                     - portfolio_volatility_penalty
                     + diversification_bonus
                     - transaction_cost
                     - concentration_penalty
        
        Diversification bonus: Reward for spreading risk
        """
        # 1. Primary return (portfolio-weighted)
        return_reward = np.log(1 + portfolio_return)
        
        # 2. Portfolio volatility penalty (uses correlation)
        vol_penalty = 0.5 * portfolio_vol
        
        # 3. Diversification bonus (KEY DIFFERENCE)
        # Reward higher diversification ratio
        diversification_bonus = 0.1 * (diversification_ratio - 1.0)
        
        # 4. Transaction cost
        cost_penalty = transaction_cost
        
        # 5. Concentration penalty
        # Penalize putting too much in one asset
        herfindahl = np.sum(self.weights ** 2)
        n_assets = self.config.n_assets
        min_h = 1 / n_assets
        concentration_penalty = 0.2 * (herfindahl - min_h) / (1 - min_h)
        
        # 6. Correlation penalty
        # Penalize holding highly correlated assets
        mean_corr = self._compute_mean_correlation()
        correlation_penalty = 0.1 * max(0, mean_corr - self.config.correlation_threshold)
        
        # Total reward
        reward = (
            return_reward
            - vol_penalty
            + diversification_bonus
            - cost_penalty
            - concentration_penalty
            - correlation_penalty
        )
        
        return reward
    
    def _compute_mean_correlation(self) -> float:
        """Compute mean pairwise correlation."""
        n = self.config.n_assets
        upper_triangle = np.triu_indices(n, k=1)
        correlations = self.correlation_matrix[upper_triangle]
        return np.mean(correlations)
    
    # ------------------------------------------------------------------------
    # Observation Construction
    # ------------------------------------------------------------------------
    
    def _get_observation(self) -> np.ndarray:
        """
        Construct multi-asset observation.
        
        Components:
        1. Market features (per asset)
        2. Correlation matrix
        3. Portfolio weights
        4. Risk metrics
        """
        # 1. Market features
        market_obs = self._get_market_features()
        
        # 2. Correlation structure (upper triangle)
        n = self.config.n_assets
        upper_triangle = np.triu_indices(n, k=1)
        corr_features = list(self.correlation_matrix[upper_triangle])
        corr_features.append(self._compute_mean_correlation())
        
        # 3. Portfolio state
        portfolio_obs = [
            *self.weights,
            self.cash / self.portfolio_value,
            self.portfolio_value / self.config.initial_capital,
            np.sum(self.weights),  # Total exposure
            np.max(self.weights),  # Max position
        ]
        
        # 4. Risk metrics
        risk_obs = [
            self._compute_portfolio_volatility(),
            self._compute_diversification_ratio(),
            np.sum(self.weights > 0.01),  # Number of positions
            self._compute_mean_correlation(),
        ]
        
        # Combine
        obs = np.array(
            market_obs + corr_features + portfolio_obs + risk_obs,
            dtype=np.float32
        )
        
        return np.nan_to_num(obs, nan=0.0)
    
    def _get_market_features(self) -> List[float]:
        """Get market features for all assets."""
        features = []
        for i in range(self.config.n_assets):
            # Simplified - in production, fetch from data
            features.extend([
                np.random.rand(),  # price
                np.random.randn() * 0.01,  # return
                np.abs(np.random.randn()) * 0.01,  # volatility
                np.random.rand(),  # volume
                np.random.rand(),  # RSI
                np.random.randn() * 0.01,  # MACD
            ])
        return features
    
    def _get_market_returns(self) -> np.ndarray:
        """Get market returns for all assets."""
        # Simplified - in production, fetch from data
        returns = np.random.randn(self.config.n_assets) * 0.01
        return returns
    
    def _get_info(self) -> Dict:
        """Get info dictionary."""
        return {
            'step': self.current_step,
            'portfolio_value': self.portfolio_value,
            'weights': self.weights.copy(),
            'cash_fraction': self.cash / self.portfolio_value,
            'portfolio_volatility': self._compute_portfolio_volatility(),
            'diversification_ratio': self._compute_diversification_ratio(),
            'mean_correlation': self._compute_mean_correlation(),
            'num_positions': np.sum(self.weights > 0.01),
            'max_position': np.max(self.weights),
            'total_exposure': np.sum(self.weights),
        }


# ============================================================================
# Example Usage
# ============================================================================

if __name__ == "__main__":
    # Create sample data
    dates = pd.date_range('2020-01-01', '2023-12-31', freq='D')
    n_assets = 5
    
    data_list = []
    for asset_id in range(n_assets):
        df = pd.DataFrame({
            'Date': dates,
            'Asset': asset_id,
            'Close': 100 + np.cumsum(np.random.randn(len(dates)) * 0.5),
            'Returns': np.random.randn(len(dates)) * 0.01,
        })
        data_list.append(df)
    
    data = pd.concat(data_list).set_index(['Date', 'Asset'])
    
    # Create multi-asset environment
    config = MultiAssetConfig(
        n_assets=5,
        max_position_per_asset=0.3,
        min_cash_buffer=0.05,
        min_assets_held=3,
    )
    
    env = MultiAssetPortfolioEnv(data, config)
    
    # Test episode
    obs, info = env.reset()
    
    print("\n" + "="*60)
    print("MULTI-ASSET PORTFOLIO ENVIRONMENT TEST")
    print("="*60)
    
    for i in range(5):
        # Random action (target portfolio weights)
        action = env.action_space.sample()
        
        obs, reward, done, truncated, info = env.step(action)
        
        print(f"\nStep {i+1}:")
        print(f"  Portfolio Value: ${info['portfolio_value']:,.2f}")
        print(f"  Weights: {np.round(info['weights'], 3)}")
        print(f"  Cash: {info['cash_fraction']*100:.1f}%")
        print(f"  Diversification Ratio: {info['diversification_ratio']:.2f}")
        print(f"  Mean Correlation: {info['mean_correlation']:.2f}")
        print(f"  Reward: {reward:.4f}")
        
        if done:
            break
    
    print("\n" + "="*60)
    print("✅ Multi-Asset Environment Test Complete!")
    print("="*60)
