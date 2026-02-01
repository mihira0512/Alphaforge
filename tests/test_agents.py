"""Test agents."""

import pytest
import numpy as np
from rltrading.env import TradingEnv, TradingEnvConfig
from rltrading.agents import PPOAgent


def create_test_env():
    """Create test environment."""
    import pandas as pd
    
    dates = pd.date_range('2020-01-01', periods=100, freq='D')
    df = pd.DataFrame({
        'Date': dates,
        'Symbol': 0,
        'Close_Normalized': np.random.randn(100),
        'Returns': np.random.normal(0.001, 0.02, 100),
        'Rolling_Std': np.abs(np.random.normal(0.01, 0.002, 100)),
        'Volume': np.random.rand(100),
        'RSI': np.random.uniform(30, 70, 100),
        'MACD': np.random.randn(100) * 0.01,
    })
    data = df.set_index(['Date', 'Symbol'])
    
    return TradingEnv(data, TradingEnvConfig(n_assets=1))


class TestPPOAgent:
    """Test PPO agent."""
    
    def test_agent_creation(self):
        """Test agent can be created."""
        env = create_test_env()
        agent = PPOAgent(env, learning_rate=0.001)
        
        assert agent.model is not None
    
    def test_predict(self):
        """Test prediction."""
        env = create_test_env()
        agent = PPOAgent(env)
        
        obs, _ = env.reset()
        action, _ = agent.predict(obs)
        
        assert action.shape == env.action_space.shape
    
    def test_train_short(self):
        """Test training for few steps."""
        env = create_test_env()
        agent = PPOAgent(env, learning_rate=0.001)
        
        # Short training
        agent.train(total_timesteps=100)
        
        # Should still be able to predict
        obs, _ = env.reset()
        action, _ = agent.predict(obs)
        
        assert action is not None


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
