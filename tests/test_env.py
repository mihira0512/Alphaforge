"""Test suite for trading environment."""

import pytest
import numpy as np
import pandas as pd
from rltrading.env import TradingEnv, TradingEnvConfig


def create_sample_data(n_days=100, n_assets=1):
    """Create sample market data for testing."""
    dates = pd.date_range('2020-01-01', periods=n_days, freq='D')
    data_list = []
    
    for asset_id in range(n_assets):
        df = pd.DataFrame({
            'Date': dates,
            'Symbol': asset_id,
            'Close_Normalized': np.random.randn(n_days),
            'Returns': np.random.normal(0.001, 0.02, n_days),
            'Rolling_Std': np.abs(np.random.normal(0.01, 0.002, n_days)),
            'Volume': np.random.rand(n_days),
            'RSI': np.random.uniform(30, 70, n_days),
            'MACD': np.random.randn(n_days) * 0.01,
        })
        data_list.append(df)
    
    return pd.concat(data_list).set_index(['Date', 'Symbol'])


class TestTradingEnv:
    """Test trading environment functionality."""
    
    def test_env_initialization(self):
        """Test environment can be initialized."""
        data = create_sample_data()
        config = TradingEnvConfig(n_assets=1)
        env = TradingEnv(data, config)
        
        assert env.observation_space.shape[0] > 0
        assert env.action_space.shape[0] == 2  # 1 asset + cash
    
    def test_reset(self):
        """Test reset returns valid observation."""
        data = create_sample_data()
        env = TradingEnv(data, TradingEnvConfig(n_assets=1))
        
        obs, info = env.reset(seed=42)
        
        assert obs.shape == env.observation_space.shape
        assert not np.any(np.isnan(obs))
        assert 'portfolio_value' in info
    
    def test_step(self):
        """Test step returns valid outputs."""
        data = create_sample_data()
        env = TradingEnv(data, TradingEnvConfig(n_assets=1))
        
        obs, _ = env.reset(seed=42)
        action = env.action_space.sample()
        
        obs, reward, terminated, truncated, info = env.step(action)
        
        assert obs.shape == env.observation_space.shape
        assert isinstance(reward, (int, float))
        assert isinstance(terminated, bool)
        assert 'portfolio_value' in info
    
    def test_episode_completion(self):
        """Test full episode can complete."""
        data = create_sample_data(n_days=50)
        config = TradingEnvConfig(n_assets=1, max_steps=20)
        env = TradingEnv(data, config)
        
        obs, _ = env.reset(seed=42)
        done = False
        steps = 0
        
        while not done and steps < 100:
            action = env.action_space.sample()
            obs, reward, terminated, truncated, info = env.step(action)
            done = terminated or truncated
            steps += 1
        
        assert done or steps >= config.max_steps
    
    def test_portfolio_value_tracking(self):
        """Test portfolio value is tracked correctly."""
        data = create_sample_data()
        env = TradingEnv(data, TradingEnvConfig(n_assets=1))
        
        obs, info = env.reset()
        initial_value = info['portfolio_value']
        
        action = env.action_space.sample()
        obs, reward, terminated, truncated, info = env.step(action)
        
        assert info['portfolio_value'] > 0
        # Portfolio value should change
        assert info['portfolio_value'] != initial_value


class TestRewardFunctions:
    """Test reward function implementations."""
    
    def test_simple_return_reward(self):
        """Test simple return reward."""
        from rltrading.env import SimpleReturnReward
        
        reward_fn = SimpleReturnReward()
        reward = reward_fn.compute(portfolio_return=0.01)
        
        assert reward == 0.01
    
    def test_production_reward(self):
        """Test production reward function."""
        from rltrading.env import ProductionRewardFunction, RewardConfig
        
        config = RewardConfig()
        reward_fn = ProductionRewardFunction(config)
        
        reward = reward_fn.compute(
            portfolio_return=0.01,
            portfolio_value=101000,
            prev_value=100000,
            weights=np.array([0.5]),
            prev_weights=np.array([0.4]),
            state_info={
                'rolling_volatility': 0.01,
                'current_drawdown': 0.0,
                'value_at_risk': 0.02,
                'leverage': 1.0,
                'sharpe_ratio': 1.5,
                'total_return': 0.01,
            }
        )
        
        assert isinstance(reward, (int, float))
        assert not np.isnan(reward)


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
