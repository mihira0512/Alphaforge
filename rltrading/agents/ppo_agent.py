"""PPO agent wrapper for Stable-Baselines3."""

import numpy as np
from pathlib import Path
from typing import Optional, Dict
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback
from rltrading.agents.base_agent import BaseAgent


class PPOAgent(BaseAgent):
    """PPO agent using Stable-Baselines3."""
    
    def __init__(
        self,
        env,
        learning_rate: float = 3e-4,
        n_steps: int = 2048,
        batch_size: int = 64,
        n_epochs: int = 10,
        gamma: float = 0.99,
        **kwargs
    ):
        super().__init__(env)
        
        self.model = PPO(
            "MlpPolicy",
            env,
            learning_rate=learning_rate,
            n_steps=n_steps,
            batch_size=batch_size,
            n_epochs=n_epochs,
            gamma=gamma,
            verbose=1,
            **kwargs
        )
    
    def train(self, total_timesteps: int, callback=None):
        """Train the agent."""
        self.model.learn(
            total_timesteps=total_timesteps,
            callback=callback
        )
    
    def predict(self, observation: np.ndarray, deterministic: bool = True):
        """Predict action."""
        return self.model.predict(observation, deterministic=deterministic)
    
    def save(self, path: str):
        """Save model."""
        self.model.save(path)
    
    def load(self, path: str):
        """Load model."""
        self.model = PPO.load(path, env=self.env)


class TradingMetricsCallback(BaseCallback):
    """Custom callback for logging trading metrics."""
    
    def __init__(self, eval_freq: int = 10000, verbose: int = 0):
        super().__init__(verbose)
        self.eval_freq = eval_freq
    
    def _on_step(self) -> bool:
        if self.n_calls % self.eval_freq == 0:
            # Log custom metrics
            if 'portfolio_value' in self.locals.get('infos', [{}])[0]:
                info = self.locals['infos'][0]
                self.logger.record("trading/portfolio_value", info.get('portfolio_value', 0))
                self.logger.record("trading/sharpe_ratio", info.get('sharpe_ratio', 0))
                self.logger.record("trading/max_drawdown", info.get('max_drawdown', 0))
        
        return True
