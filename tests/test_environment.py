"""
Simple unit tests for the trading environment.

Run with: pytest tests/test_environment.py
"""

import pytest
import numpy as np
import pandas as pd
from datetime import datetime, timedelta

from config.env_config import EnvironmentConfig
from environments.trading_env import TradingEnvironment
from environments.reward_functions import (
    BaselineReward,
    VolatilityPenalizedReward,
    DrawdownPenalizedReward,
    create_reward_function
)


@pytest.fixture
def sample_data():
    """Create sample preprocessed data for testing."""
    dates = pd.date_range(start='2020-01-01', end='2020-12-31', freq='D')
    n_dates = len(dates)
    
    # Create synthetic data for 2 assets
    tickers = ['ASSET1', 'ASSET2']
    data_list = []
    
    for ticker in tickers:
        returns = np.random.normal(0.001, 0.01, n_dates)
        prices = 100 * np.exp(np.cumsum(returns))
        
        df = pd.DataFrame({
            'Close': prices,
            'Close_Normalized': (prices - prices.mean()) / prices.std(),
            'Returns': returns,
            'Rolling_Std': np.abs(np.random.normal(0.01, 0.002, n_dates)),
            'Ticker': ticker
        }, index=dates)
        
        data_list.append(df)
    
    combined = pd.concat(data_list, keys=tickers, names=['Ticker', 'Date'])
    combined = combined.swaplevel().sort_index()
    
    return combined


@pytest.fixture
def env_config():
    """Create test environment configuration."""
    return EnvironmentConfig(
        tickers=['ASSET1', 'ASSET2'],
        episode_length=50,
        transaction_cost_pct=0.001,
        reward_type='baseline',
        use_technical_indicators=False,
        seed=42
    )


def test_environment_initialization(sample_data, env_config):
    """Test that environment initializes correctly."""
    env = TradingEnvironment(sample_data, env_config, mode='train')
    
    assert env.n_assets == 2
    assert env.observation_space.shape[0] > 0
    assert env.action_space.shape[0] == 3  # 2 assets + cash


def test_environment_reset(sample_data, env_config):
    """Test environment reset."""
    env = TradingEnvironment(sample_data, env_config, mode='train')
    obs, info = env.reset(seed=42)
    
    assert obs.shape == env.observation_space.shape
    assert env.portfolio_value == env.initial_capital
    assert env.current_step == 0
    assert np.sum(env.portfolio_weights) + env.cash_fraction == pytest.approx(1.0, abs=0.01)


def test_environment_step(sample_data, env_config):
    """Test environment step function."""
    env = TradingEnvironment(sample_data, env_config, mode='train')
    obs, info = env.reset(seed=42)
    
    # Take a random action
    action = np.array([0.4, 0.3, 0.3])  # 40% asset1, 30% asset2, 30% cash
    
    next_obs, reward, terminated, truncated, info = env.step(action)
    
    assert next_obs.shape == env.observation_space.shape
    assert isinstance(reward, (int, float))
    assert isinstance(terminated, bool)
    assert 'portfolio_value' in info
    assert env.current_step == 1


def test_action_normalization(sample_data, env_config):
    """Test that actions are properly normalized to sum to 1."""
    env = TradingEnvironment(sample_data, env_config, mode='train')
    env.reset(seed=42)
    
    # Test various actions
    test_actions = [
        np.array([1.0, 0.0, 0.0]),
        np.array([0.5, 0.5, 0.5]),
        np.array([0.3, 0.3, 0.4]),
        np.array([10.0, 5.0, 2.0]),  # Large values
    ]
    
    for action in test_actions:
        weights, cash = env._process_action(action)
        total = np.sum(weights) + cash
        assert total == pytest.approx(1.0, abs=1e-6), \
            f"Weights don't sum to 1: {weights}, cash: {cash}, total: {total}"


def test_transaction_costs(sample_data, env_config):
    """Test that transaction costs are computed correctly."""
    env = TradingEnvironment(sample_data, env_config, mode='train')
    env.reset(seed=42)
    
    current_weights = np.array([0.5, 0.5])
    current_cash = 0.0
    target_weights = np.array([0.3, 0.3])
    target_cash = 0.4
    
    cost = env._compute_transaction_cost(
        current_weights, current_cash, target_weights, target_cash
    )
    
    # Cost should be positive and proportional to turnover
    assert cost >= 0
    assert cost <= env_config.total_transaction_cost  # Max cost is 100% turnover


def test_episode_termination(sample_data, env_config):
    """Test that episodes terminate correctly."""
    env = TradingEnvironment(sample_data, env_config, mode='train')
    env.reset(seed=42)
    
    # Run until termination
    done = False
    steps = 0
    max_steps = env_config.episode_length + 10  # Safety margin
    
    while not done and steps < max_steps:
        action = env.action_space.sample()
        _, _, terminated, truncated, _ = env.step(action)
        done = terminated or truncated
        steps += 1
    
    assert done, "Episode did not terminate"
    assert steps <= env_config.episode_length + 1, f"Episode too long: {steps} steps"


def test_baseline_reward():
    """Test baseline reward function."""
    reward_fn = BaselineReward()
    
    reward = reward_fn.compute(
        portfolio_return=0.01,  # 1% return
        portfolio_value=100000,
        transaction_cost=0.001,  # 0.1% cost
        state_info={}
    )
    
    assert reward == pytest.approx(0.01 - 0.001)


def test_volatility_reward():
    """Test volatility-penalized reward."""
    reward_fn = VolatilityPenalizedReward(penalty_coef=0.5)
    
    reward = reward_fn.compute(
        portfolio_return=0.01,
        portfolio_value=100000,
        transaction_cost=0.001,
        state_info={'rolling_volatility': 0.02}
    )
    
    expected = 0.01 - 0.001 - 0.5 * 0.02
    assert reward == pytest.approx(expected)


def test_drawdown_reward():
    """Test drawdown-penalized reward."""
    reward_fn = DrawdownPenalizedReward(penalty_coef=0.3)
    
    reward = reward_fn.compute(
        portfolio_return=0.01,
        portfolio_value=100000,
        transaction_cost=0.001,
        state_info={'current_drawdown': -0.1}  # 10% drawdown
    )
    
    expected = 0.01 - 0.001 - 0.3 * 0.1
    assert reward == pytest.approx(expected)


def test_reward_factory():
    """Test reward function factory."""
    # Test all reward types
    baseline = create_reward_function("baseline")
    assert isinstance(baseline, BaselineReward)
    
    volatility = create_reward_function("volatility", penalty_coef=0.5)
    assert isinstance(volatility, VolatilityPenalizedReward)
    
    drawdown = create_reward_function("drawdown", penalty_coef=0.3)
    assert isinstance(drawdown, DrawdownPenalizedReward)


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
