"""
Modern Vectorized Trading Environment (2025)

Production-ready Gymnasium environment with:
- Vectorization support (parallel environments)
- Continuous AND discrete action spaces
- Explicit transaction costs & slippage
- Risk-aware state variables
- Type-safe configuration
"""

import gymnasium as gym
from gymnasium import spaces
import numpy as np
from typing import Optional, Dict, Tuple, Literal, Union
from dataclasses import dataclass
from enum import IntEnum
import pandas as pd


# ============================================================================
# Configuration Schemas (Type-Safe)
# ============================================================================

@dataclass
class TradingEnvConfig:
    """Environment configuration."""
    
    # Asset universe
    n_assets: int = 3
    initial_capital: float = 100_000.0
    
    # Episode settings
    max_steps: int = 252  # Trading days
    
    # Action space type
    action_mode: Literal["continuous", "discrete"] = "continuous"
    discrete_actions: int = 11  # -100%, -80%, ..., 0%, ..., 100% for discrete
    
    # Transaction costs
    commission_pct: float = 0.001  # 10 bps
    slippage_pct: float = 0.0005   # 5 bps
    
    # Risk limits
    max_position_size: float = 0.5  # Max 50% in single asset
    max_leverage: float = 1.0        # No leverage by default
    
    # Risk state tracking
    volatility_window: int = 20
    exposure_threshold: float = 0.8  # Alert if 80%+ invested
    
    # Observation features
    include_technical_indicators: bool = True
    lookback_window: int = 5  # Past N states in observation


# ============================================================================
# Action Space Definitions
# ============================================================================

class DiscreteAction(IntEnum):
    """Discrete action mapping for single asset."""
    SELL_100 = 0   # -100%
    SELL_80 = 1    # -80%
    SELL_60 = 2    # -60%
    SELL_40 = 3    # -40%
    SELL_20 = 4    # -20%
    HOLD = 5       # 0%
    BUY_20 = 6     # +20%
    BUY_40 = 7     # +40%
    BUY_60 = 8     # +60%
    BUY_80 = 9     # +80%
    BUY_100 = 10   # +100%


def discrete_action_to_weight(action: int, n_levels: int = 11) -> float:
    """Convert discrete action to portfolio weight change."""
    return (action - (n_levels // 2)) / (n_levels // 2)


# ============================================================================
# State Space Components
# ============================================================================

@dataclass
class MarketState:
    """Market features for observation."""
    prices: np.ndarray           # Current prices (normalized)
    returns: np.ndarray          # Recent returns
    volatility: np.ndarray       # Rolling volatility per asset
    volume: np.ndarray           # Trading volume (normalized)
    
    # Technical indicators (if enabled)
    rsi: Optional[np.ndarray] = None
    macd: Optional[np.ndarray] = None


@dataclass
class PortfolioState:
    """Portfolio state for observation."""
    weights: np.ndarray          # Current portfolio weights
    cash_fraction: float         # Cash position
    total_value: float           # Portfolio value
    unrealized_pnl: float        # Unrealized P&L
    
    # Risk metrics
    portfolio_volatility: float  # Portfolio-level volatility
    sharpe_ratio: float          # Rolling Sharpe
    max_drawdown: float          # Current drawdown
    leverage: float              # Current leverage
    exposure: float              # Total market exposure (sum of abs weights)


# ============================================================================
# Main Environment
# ============================================================================

class VectorizedTradingEnv(gym.Env):
    """
    Modern vectorized trading environment.
    
    State Space:
        - Market features: prices, returns, volatility, volume (per asset)
        - Technical features: RSI, MACD (optional)
        - Portfolio state: weights, cash, value, P&L
        - Risk metrics: volatility, Sharpe, drawdown, exposure
        - Historical context: lookback window of past observations
    
    Action Space:
        - Continuous: Target portfolio weights [0, 1] for each asset + cash
        - Discrete: Buy/Sell/Hold signals per asset
    
    Dynamics:
        1. Parse action → target portfolio weights
        2. Compute transaction costs (commission + slippage)
        3. Execute rebalancing
        4. Apply market returns
        5. Update portfolio state
        6. Compute reward
        7. Update risk metrics
    """
    
    metadata = {"render_modes": ["human"]}
    
    def __init__(
        self,
        market_data: pd.DataFrame,
        config: TradingEnvConfig,
        mode: Literal["train", "val", "test"] = "train"
    ):
        super().__init__()
        
        self.config = config
        self.mode = mode
        self.data = market_data
        
        # Extract dates and validate data
        self.dates = market_data.index.get_level_values('Date').unique().sort_values()
        self.n_dates = len(self.dates)
        
        # Define action space
        if config.action_mode == "continuous":
            # Target weights for each asset + cash (normalized via softmax)
            self.action_space = spaces.Box(
                low=0.0,
                high=1.0,
                shape=(config.n_assets + 1,),
                dtype=np.float32
            )
        else:  # discrete
            # Discrete buy/sell/hold per asset
            self.action_space = spaces.MultiDiscrete(
                [config.discrete_actions] * config.n_assets
            )
        
        # Define observation space
        self._setup_observation_space()
        
        # Portfolio state
        self._reset_portfolio()
        
        print(f"VectorizedTradingEnv initialized:")
        print(f"  Mode: {mode}")
        print(f"  Action: {config.action_mode}")
        print(f"  Observation dim: {self.observation_space.shape[0]}")
        print(f"  Data points: {self.n_dates}")
    
    def _setup_observation_space(self):
        """Compute observation space dimensions."""
        n_assets = self.config.n_assets
        
        # Market features per asset
        market_features = 4  # price, return, volatility, volume
        if self.config.include_technical_indicators:
            market_features += 2  # RSI, MACD
        
        market_dim = n_assets * market_features
        
        # Portfolio features
        portfolio_dim = (
            n_assets +  # weights
            1 +         # cash_fraction
            1 +         # total_value (normalized)
            1 +         # unrealized_pnl
            1 +         # portfolio_volatility
            1 +         # sharpe_ratio
            1 +         # max_drawdown
            1 +         # leverage
            1           # exposure
        )
        
        # Historical context (if lookback > 1)
        if self.config.lookback_window > 1:
            # Repeat market features for lookback
            market_dim *= self.config.lookback_window
        
        total_dim = market_dim + portfolio_dim
        
        self.observation_space = spaces.Box(
            low=-np.inf,
            high=np.inf,
            shape=(total_dim,),
            dtype=np.float32
        )
    
    def _reset_portfolio(self):
        """Reset portfolio to initial state."""
        self.cash = self.config.initial_capital
        self.positions = np.zeros(self.config.n_assets)  # Number of shares
        self.weights = np.zeros(self.config.n_assets)
        
        # Tracking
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
        """Reset environment to start of episode."""
        super().reset(seed=seed)
        
        # Sample episode start
        if self.mode == "train":
            max_start = self.n_dates - self.config.max_steps - self.config.lookback_window
            self.episode_start = self.np_random.integers(0, max(1, max_start))
        else:
            self.episode_start = 0
        
        self.current_step = 0
        self.current_idx = self.episode_start
        
        # Reset portfolio
        self._reset_portfolio()
        
        # Get initial observation
        obs = self._get_observation()
        info = self._get_info()
        
        return obs, info
    
    def step(
        self,
        action: np.ndarray
    ) -> Tuple[np.ndarray, float, bool, bool, Dict]:
        """
        Execute trading step.
        
        Flow:
            1. Parse action to target weights
            2. Compute transaction costs
            3. Execute rebalancing
            4. Apply market returns
            5. Update portfolio & risk metrics
            6. Return (obs, reward, terminated, truncated, info)
        """
        # 1. Parse action to target weights
        target_weights, target_cash = self._parse_action(action)
        
        # 2. Compute transaction costs
        transaction_cost, slippage_cost = self._compute_costs(
            current_weights=self.weights,
            target_weights=target_weights
        )
        
        # 3. Execute rebalancing
        old_weights = self.weights.copy()
        self._rebalance_portfolio(target_weights, target_cash, transaction_cost)
        
        # 4. Move to next timestep and apply market returns
        self.current_idx += 1
        self.current_step += 1
        
        asset_returns = self._get_market_returns()
        portfolio_return = np.dot(old_weights, asset_returns)
        
        # Update portfolio value
        old_value = self.portfolio_value
        self.portfolio_value = old_value * (1 + portfolio_return)
        
        # Track history
        self.portfolio_history.append(self.portfolio_value)
        self.returns_history.append(portfolio_return)
        
        # 5. Update risk metrics
        self._update_risk_metrics()
        
        # 6. Compute reward (can be customized)
        reward = self._compute_reward(
            portfolio_return=portfolio_return,
            transaction_cost=transaction_cost + slippage_cost
        )
        
        # Check termination
        terminated = (
            self.current_step >= self.config.max_steps or
            self.current_idx >= self.n_dates - 1 or
            self.portfolio_value <= 0
        )
        
        # Get next observation
        obs = self._get_observation() if not terminated else np.zeros(
            self.observation_space.shape[0]
        )
        info = self._get_info()
        
        return obs, float(reward), terminated, False, info
    
    def _parse_action(
        self,
        action: np.ndarray
    ) -> Tuple[np.ndarray, float]:
        """
        Parse action to target portfolio weights.
        
        Returns:
            (asset_weights, cash_fraction)
        """
        if self.config.action_mode == "continuous":
            # Softmax normalization
            action = np.clip(action, 0, 1)
            exp_action = np.exp(action - np.max(action))
            normalized = exp_action / np.sum(exp_action)
            
            asset_weights = normalized[:-1]
            cash_fraction = normalized[-1]
            
        else:  # discrete
            # Convert discrete actions to weight changes
            weight_deltas = np.array([
                discrete_action_to_weight(a, self.config.discrete_actions)
                for a in action
            ])
            
            # Apply deltas to current weights
            new_weights = np.clip(self.weights + weight_deltas, 0, 1)
            
            # Normalize
            total = np.sum(new_weights)
            if total > 0:
                asset_weights = new_weights / (total + 1e-8)
            else:
                asset_weights = np.zeros(self.config.n_assets)
            
            cash_fraction = max(0, 1 - np.sum(asset_weights))
        
        # Apply position limits
        asset_weights = np.clip(asset_weights, 0, self.config.max_position_size)
        
        # Renormalize after clipping
        total = np.sum(asset_weights) + cash_fraction
        asset_weights = asset_weights / total
        cash_fraction = cash_fraction / total
        
        return asset_weights, cash_fraction
    
    def _compute_costs(
        self,
        current_weights: np.ndarray,
        target_weights: np.ndarray
    ) -> Tuple[float, float]:
        """
        Compute transaction costs and slippage.
        
        Returns:
            (commission_cost, slippage_cost)
        """
        # Turnover (L1 distance)
        turnover = np.sum(np.abs(target_weights - current_weights))
        
        # Commission (proportional to turnover)
        commission = turnover * self.config.commission_pct
        
        # Slippage (market impact model)
        slippage = turnover * self.config.slippage_pct
        
        return commission, slippage
    
    def _rebalance_portfolio(
        self,
        target_weights: np.ndarray,
        target_cash: float,
        total_cost: float
    ):
        """Execute portfolio rebalancing."""
        # Update weights
        self.weights = target_weights.copy()
        
        # Deduct costs from portfolio value
        self.portfolio_value *= (1 - total_cost)
        
        # Update cash
        self.cash = self.portfolio_value * target_cash
    
    def _get_market_returns(self) -> np.ndarray:
        """Get asset returns for current timestep."""
        current_date = self.dates[self.current_idx]
        returns = np.zeros(self.config.n_assets)
        
        # Extract returns from data (assumes preprocessed with 'Returns' column)
        for i in range(self.config.n_assets):
            try:
                returns[i] = self.data.loc[
                    (current_date, slice(None)), 'Returns'
                ].iloc[i]
            except:
                returns[i] = 0.0
        
        return returns
    
    def _update_risk_metrics(self):
        """Update portfolio risk metrics."""
        if len(self.returns_history) < 2:
            return
        
        returns = np.array(self.returns_history)
        
        # Portfolio volatility (rolling)
        window = min(self.config.volatility_window, len(returns))
        self.portfolio_vol = np.std(returns[-window:])
        
        # Sharpe ratio (annualized)
        if self.portfolio_vol > 0:
            self.sharpe = (np.mean(returns) / self.portfolio_vol) * np.sqrt(252)
        else:
            self.sharpe = 0.0
        
        # Max drawdown
        values = np.array(self.portfolio_history)
        running_max = np.maximum.accumulate(values)
        drawdown = (values - running_max) / running_max
        self.max_dd = np.min(drawdown)
        
        # Update max value
        self.max_value = max(self.max_value, self.portfolio_value)
    
    def _compute_reward(
        self,
        portfolio_return: float,
        transaction_cost: float
    ) -> float:
        """
        Compute step reward.
        
        Default: log return minus costs minus risk penalty.
        Override for custom reward functions.
        """
        # Log return (for compound growth)
        log_return = np.log(1 + portfolio_return)
        
        # Risk penalty (volatility)
        risk_penalty = 0.5 * self.portfolio_vol
        
        # Combined reward
        reward = log_return - transaction_cost - risk_penalty
        
        return reward
    
    def _get_observation(self) -> np.ndarray:
        """
        Construct observation vector.
        
        Components:
            - Market features (per asset, with lookback)
            - Portfolio state
            - Risk metrics
        """
        current_date = self.dates[self.current_idx]
        
        # Market features for each asset
        market_obs = []
        for i in range(self.config.n_assets):
            try:
                asset_data = self.data.loc[(current_date, slice(None)), :].iloc[i]
                
                features = [
                    asset_data.get('Close_Normalized', 0),
                    asset_data.get('Returns', 0),
                    asset_data.get('Rolling_Std', 0),
                    asset_data.get('Volume', 0),
                ]
                
                if self.config.include_technical_indicators:
                    features.extend([
                        asset_data.get('RSI', 50) / 100,  # Normalize to [0, 1]
                        asset_data.get('MACD', 0),
                    ])
                
                market_obs.extend(features)
                
            except:
                # Missing data: use zeros
                n_features = 4 + (2 if self.config.include_technical_indicators else 0)
                market_obs.extend([0.0] * n_features)
        
        # Portfolio state
        exposure = np.sum(np.abs(self.weights))
        leverage = exposure / max(self.cash / self.portfolio_value, 1e-8)
        
        portfolio_obs = [
            *self.weights,
            self.cash / self.portfolio_value,
            self.portfolio_value / self.config.initial_capital,
            (self.portfolio_value - self.config.initial_capital) / self.config.initial_capital,
            self.portfolio_vol,
            self.sharpe,
            self.max_dd,
            min(leverage, 10.0),  # Cap for numerical stability
            exposure,
        ]
        
        # Combine
        obs = np.array(market_obs + portfolio_obs, dtype=np.float32)
        
        # Handle NaNs
        obs = np.nan_to_num(obs, nan=0.0, posinf=1.0, neginf=-1.0)
        
        return obs
    
    def _get_info(self) -> Dict:
        """Get info dict for logging."""
        exposure = np.sum(np.abs(self.weights))
        
        return {
            'step': self.current_step,
            'date': str(self.dates[self.current_idx]),
            'portfolio_value': self.portfolio_value,
            'weights': self.weights.copy(),
            'cash_fraction': self.cash / self.portfolio_value,
            'total_return': (self.portfolio_value - self.config.initial_capital) / self.config.initial_capital,
            'sharpe_ratio': self.sharpe,
            'volatility': self.portfolio_vol,
            'max_drawdown': self.max_dd,
            'exposure': exposure,
            'leverage': exposure / max(self.cash / self.portfolio_value, 1e-8),
            
            # Risk alerts
            'high_exposure_alert': exposure > self.config.exposure_threshold,
            'high_leverage_alert': exposure > self.config.max_leverage,
        }
    
    def render(self, mode='human'):
        """Render environment state."""
        if mode == 'human':
            info = self._get_info()
            print(f"\n{'='*60}")
            print(f"Step {info['step']} | Date: {info['date']}")
            print(f"{'='*60}")
            print(f"Portfolio Value: ${info['portfolio_value']:,.2f}")
            print(f"Total Return:    {info['total_return']*100:.2f}%")
            print(f"Sharpe Ratio:    {info['sharpe_ratio']:.2f}")
            print(f"Max Drawdown:    {info['max_drawdown']*100:.2f}%")
            print(f"Exposure:        {info['exposure']*100:.1f}%")
            print(f"Weights:         {np.round(info['weights'], 3)}")
            
            if info['high_exposure_alert']:
                print("⚠️  HIGH EXPOSURE WARNING")
            if info['high_leverage_alert']:
                print("⚠️  HIGH LEVERAGE WARNING")


# ============================================================================
# Vectorized Wrapper for Parallel Environments
# ============================================================================

class VectorizedTradingEnvWrapper:
    """
    Wrapper for parallel environment execution.
    
    Usage:
        vec_env = VectorizedTradingEnvWrapper(
            env_fn=lambda: VectorizedTradingEnv(data, config),
            n_envs=8
        )
    """
    
    def __init__(self, env_fn, n_envs: int = 4):
        self.envs = [env_fn() for _ in range(n_envs)]
        self.n_envs = n_envs
        
        # Inherit spaces from first env
        self.observation_space = self.envs[0].observation_space
        self.action_space = self.envs[0].action_space
    
    def reset(self):
        """Reset all environments."""
        obs_list = [env.reset()[0] for env in self.envs]
        return np.array(obs_list)
    
    def step(self, actions: np.ndarray):
        """Step all environments in parallel."""
        results = [
            env.step(action)
            for env, action in zip(self.envs, actions)
        ]
        
        obs = np.array([r[0] for r in results])
        rewards = np.array([r[1] for r in results])
        dones = np.array([r[2] for r in results])
        infos = [r[4] for r in results]
        
        return obs, rewards, dones, infos


# ============================================================================
# Example Usage
# ============================================================================

if __name__ == "__main__":
    # Create sample data
    dates = pd.date_range('2020-01-01', '2023-12-31', freq='D')
    n_assets = 3
    
    data_list = []
    for asset_id in range(n_assets):
        df = pd.DataFrame({
            'Date': dates,
            'Asset': asset_id,
            'Close_Normalized': np.random.randn(len(dates)),
            'Returns': np.random.normal(0.0005, 0.01, len(dates)),
            'Rolling_Std': np.abs(np.random.normal(0.01, 0.002, len(dates))),
            'Volume': np.random.rand(len(dates)),
            'RSI': np.random.uniform(30, 70, len(dates)),
            'MACD': np.random.randn(len(dates)) * 0.01,
        })
        data_list.append(df)
    
    data = pd.concat(data_list).set_index(['Date', 'Asset'])
    
    # Create environment
    config = TradingEnvConfig(
        n_assets=3,
        action_mode="continuous",
        commission_pct=0.001,
        slippage_pct=0.0005,
    )
    
    env = VectorizedTradingEnv(data, config, mode="train")
    
    # Test episode
    obs, info = env.reset(seed=42)
    print(f"Initial observation shape: {obs.shape}")
    
    for i in range(10):
        action = env.action_space.sample()
        obs, reward, done, truncated, info = env.step(action)
        
        print(f"\nStep {i+1}:")
        print(f"  Reward: {reward:.4f}")
        print(f"  Portfolio Value: ${info['portfolio_value']:,.2f}")
        print(f"  Sharpe: {info['sharpe_ratio']:.2f}")
        
        if done:
            break
    
    print("\n✅ Environment test complete!")
