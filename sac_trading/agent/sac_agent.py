"""SAC agent wrapper for trading."""

from stable_baselines3 import SAC
from stable_baselines3.common.callbacks import BaseCallback, EvalCallback
import numpy as np
from typing import Optional


class SACTradingAgent:
    """
    SAC agent optimized for trading.
    
    Wrapper around Stable-Baselines3 SAC with trading-specific configs.
    """
    
    def __init__(
        self,
        env,
        learning_rate: float = 3e-4,
        buffer_size: int = 100_000,
        batch_size: int = 256,
        gamma: float = 0.99,
        tau: float = 0.005,
        ent_coef: str = 'auto',
        policy_kwargs: Optional[dict] = None,
        **kwargs
    ):
        """Initialize SAC agent."""
        
        # Default policy architecture
        if policy_kwargs is None:
            policy_kwargs = {
                'net_arch': [256, 256],
            }
        
        self.model = SAC(
            policy="MlpPolicy",
            env=env,
            learning_rate=learning_rate,
            buffer_size=buffer_size,
            batch_size=batch_size,
            gamma=gamma,
            tau=tau,
            ent_coef=ent_coef,
            policy_kwargs=policy_kwargs,
            verbose=1,
            **kwargs
        )
    
    def train(
        self,
        total_timesteps: int,
        callback=None,
        log_interval: int = 10
    ):
        """Train the agent."""
        self.model.learn(
            total_timesteps=total_timesteps,
            callback=callback,
            log_interval=log_interval
        )
    
    def predict(
        self,
        observation: np.ndarray,
        deterministic: bool = True
    ):
        """Predict action from observation."""
        return self.model.predict(observation, deterministic=deterministic)
    
    def save(self, path: str):
        """Save model to disk."""
        self.model.save(path)
    
    @classmethod
    def load(cls, path: str, env):
        """Load model from disk."""
        agent = cls(env)
        agent.model = SAC.load(path, env=env)
        return agent


class TradingMetricsCallback(BaseCallback):
    """Custom callback for logging trading-specific metrics."""
    
    def __init__(self, verbose: int = 0):
        super().__init__(verbose)
        self.episode_returns = []
        self.episode_sharpes = []
    
    def _on_step(self) -> bool:
        """Called at each step."""
        # Log custom metrics from info
        if len(self.locals.get('infos', [])) > 0:
            info = self.locals['infos'][0]
            
            if 'total_return' in info:
                self.logger.record("trading/total_return", info['total_return'])
            if 'sharpe' in info:
                self.logger.record("trading/sharpe", info['sharpe'])
            if 'portfolio_value' in info:
                self.logger.record("trading/portfolio_value", info['portfolio_value'])
            if 'position_weight' in info:
                self.logger.record("trading/position_weight", info['position_weight'])
        
        return True
