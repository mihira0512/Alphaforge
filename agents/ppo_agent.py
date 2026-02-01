"""
PPO Trading Agent

Wrapper around Stable-Baselines3's PPO implementation
with custom callbacks for trading-specific logging and evaluation.
"""

from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback, EvalCallback, CheckpointCallback
from stable_baselines3.common.vec_env import DummyVecEnv
from stable_baselines3.common.monitor import Monitor
import numpy as np
import pandas as pd
from pathlib import Path
from typing import Optional, List, Dict, Any
import warnings

from config.agent_config import AgentConfig
from environments.trading_env import TradingEnvironment
from evaluation.metrics import compute_all_metrics


class TradingMetricsCallback(BaseCallback):
    """
    Custom callback to log trading-specific metrics during training.
    
    Logs to TensorBoard:
    - Portfolio metrics (value, return, Sharpe ratio)
    - Action statistics (weight distribution)
    - Drawdown statistics
    """
    
    def __init__(self, verbose: int = 0):
        super().__init__(verbose)
        self.episode_returns = []
        self.episode_portfolio_values = []
        
    def _on_step(self) -> bool:
        """Called at each environment step."""
        # Access environment info
        if len(self.model.ep_info_buffer) > 0:
            for info in self.model.ep_info_buffer:
                if 'episode' in info:
                    # Episode just finished
                    ep_return = info['episode']['r']
                    ep_length = info['episode']['l']
                    
                    self.logger.record('episode/return', ep_return)
                    self.logger.record('episode/length', ep_length)
        
        return True
    
    def _on_rollout_end(self) -> None:
        """Called at the end of each rollout."""
        # Log additional statistics if available
        pass


class PPOTradingAgent:
    """
    PPO agent for trading with custom training and evaluation.
    
    Wraps Stable-Baselines3 PPO with trading-specific utilities.
    """
    
    def __init__(
        self,
        env: TradingEnvironment,
        config: AgentConfig,
        tensorboard_log: Optional[str] = None
    ):
        """
        Args:
            env: Trading environment
            config: Agent configuration
            tensorboard_log: Path for TensorBoard logs
        """
        self.env = env
        self.config = config
        
        # Wrap environment for SB3
        if not isinstance(env, DummyVecEnv):
            self.env = DummyVecEnv([lambda: Monitor(env)])
        
        # Create PPO model
        kwargs = config.to_sb3_kwargs()
        if tensorboard_log:
            kwargs['tensorboard_log'] = tensorboard_log
        
        self.model = PPO(
            env=self.env,
            **kwargs
        )
        
        print(f"PPO Agent initialized:")
        print(f"  Policy: {config.policy}")
        print(f"  Learning rate: {config.learning_rate}")
        print(f"  Network: {config.net_arch}")
        
    def train(
        self,
        total_timesteps: Optional[int] = None,
        eval_env: Optional[TradingEnvironment] = None,
        checkpoint_dir: Optional[str] = None,
        callbacks: Optional[List[BaseCallback]] = None
    ):
        """
        Train the agent.
        
        Args:
            total_timesteps: Number of timesteps to train (uses config if None)
            eval_env: Environment for evaluation during training
            checkpoint_dir: Directory to save checkpoints
            callbacks: Additional callbacks
        """
        if total_timesteps is None:
            total_timesteps = self.config.total_timesteps
        
        # Setup callbacks
        callback_list = []
        
        # Add custom trading metrics callback
        callback_list.append(TradingMetricsCallback())
        
        # Add eval callback if eval_env provided
        if eval_env is not None:
            eval_callback = EvalCallback(
                eval_env=DummyVecEnv([lambda: Monitor(eval_env)]),
                eval_freq=self.config.eval_freq,
                n_eval_episodes=self.config.n_eval_episodes,
                deterministic=True,
                verbose=1
            )
            callback_list.append(eval_callback)
        
        # Add checkpoint callback
        if checkpoint_dir:
            Path(checkpoint_dir).mkdir(parents=True, exist_ok=True)
            checkpoint_callback = CheckpointCallback(
                save_freq=self.config.save_freq,
                save_path=checkpoint_dir,
                name_prefix='ppo_trading'
            )
            callback_list.append(checkpoint_callback)
        
        # Add user-provided callbacks
        if callbacks:
            callback_list.extend(callbacks)
        
        # Train
        print(f"\nTraining for {total_timesteps:,} timesteps...")
        self.model.learn(
            total_timesteps=total_timesteps,
            callback=callback_list,
            progress_bar=True
        )
        
        print("Training complete!")
        
    def predict(
        self,
        observation: np.ndarray,
        deterministic: bool = True
    ) -> tuple:
        """
        Predict action given observation.
        
        Args:
            observation: Environment observation
            deterministic: Whether to use deterministic policy
            
        Returns:
            Tuple of (action, state)
        """
        return self.model.predict(observation, deterministic=deterministic)
    
    def evaluate(
        self,
        env: TradingEnvironment,
        n_episodes: int = 10,
        deterministic: bool = True
    ) -> Dict[str, Any]:
        """
        Evaluate agent on environment.
        
        Args:
            env: Environment to evaluate on
            n_episodes: Number of episodes
            deterministic: Whether to use deterministic policy
            
        Returns:
            Dictionary of evaluation results
        """
        print(f"\nEvaluating agent for {n_episodes} episodes...")
        
        episode_returns = []
        episode_lengths = []
        all_portfolio_values = []
        all_returns = []
        
        for ep in range(n_episodes):
            obs, info = env.reset()
            done = False
            episode_return = 0
            steps = 0
            portfolio_values = [info.get('portfolio_value', env.initial_capital)]
            returns = []
            
            while not done:
                action, _ = self.predict(obs, deterministic=deterministic)
                obs, reward, terminated, truncated, info = env.step(action)
                done = terminated or truncated
                
                episode_return += reward
                steps += 1
                
                portfolio_values.append(info.get('portfolio_value', 0))
                if 'total_return' in info:
                    returns.append(info['total_return'])
            
            episode_returns.append(episode_return)
            episode_lengths.append(steps)
            all_portfolio_values.append(portfolio_values)
            all_returns.append(returns)
            
            print(f"  Episode {ep+1}/{n_episodes}: "
                  f"Return = {episode_return:.4f}, "
                  f"Steps = {steps}, "
                  f"Final Value = ${portfolio_values[-1]:,.2f}")
        
        # Compute metrics from final episode (for simplicity)
        final_values = all_portfolio_values[-1]
        returns_series = np.diff(final_values) / final_values[:-1]
        
        metrics = compute_all_metrics(returns_series, final_values)
        
        results = {
            'mean_episode_return': np.mean(episode_returns),
            'std_episode_return': np.std(episode_returns),
            'mean_episode_length': np.mean(episode_lengths),
            'metrics': metrics,
            'all_portfolio_values': all_portfolio_values,
            'all_returns': all_returns
        }
        
        print(f"\nEvaluation Results:")
        print(f"  Mean Episode Return: {results['mean_episode_return']:.4f}")
        print(f"  Sharpe Ratio: {metrics['sharpe_ratio']:.2f}")
        print(f"  Max Drawdown: {metrics['max_drawdown']:.2%}")
        
        return results
    
    def save(self, path: str):
        """Save model to file."""
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        self.model.save(path)
        print(f"Model saved to: {path}")
    
    def load(self, path: str):
        """Load model from file."""
        self.model = PPO.load(path, env=self.env)
        print(f"Model loaded from: {path}")
    
    @classmethod
    def from_pretrained(
        cls,
        path: str,
        env: TradingEnvironment,
        config: AgentConfig
    ) -> 'PPOTradingAgent':
        """
        Load pretrained agent.
        
        Args:
            path: Path to saved model
            env: Environment to use
            config: Agent configuration
            
        Returns:
            Loaded agent
        """
        agent = cls(env, config)
        agent.load(path)
        return agent
