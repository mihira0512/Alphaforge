"""Training orchestration with evaluation and checkpointing."""

from pathlib import Path
from typing import Optional
import numpy as np


class Trainer:
    """Handles complete training workflow."""
    
    def __init__(
        self,
        agent,
        env,
        eval_env=None,
        config: Optional[dict] = None
    ):
        self.agent = agent
        self.env = env
        self.eval_env = eval_env or env
        self.config = config or {}
    
    def train(
        self,
        total_timesteps: int,
        save_freq: Optional[int] = None,
        eval_freq: Optional[int] = None,
        save_dir: str = "./checkpoints"
    ):
        """Run full training loop with checkpointing."""
        
        # Setup callbacks
        callbacks = []
        
        if save_freq:
            from stable_baselines3.common.callbacks import CheckpointCallback
            callbacks.append(
                CheckpointCallback(
                    save_freq=save_freq,
                    save_path=save_dir,
                    name_prefix="agent"
                )
            )
        
        if eval_freq and self.eval_env:
            from stable_baselines3.common.callbacks import EvalCallback
            callbacks.append(
                EvalCallback(
                    self.eval_env,
                    eval_freq=eval_freq,
                    n_eval_episodes=10,
                    deterministic=True
                )
            )
        
        # Train
        self.agent.train(
            total_timesteps=total_timesteps,
            callback=callbacks if callbacks else None
        )
    
    def evaluate(self, n_episodes: int = 10):
        """Evaluate agent performance."""
        episode_rewards = []
        episode_lengths = []
        
        for _ in range(n_episodes):
            obs, _ = self.eval_env.reset()
            done = False
            episode_reward = 0
            episode_length = 0
            
            while not done:
                action, _ = self.agent.predict(obs, deterministic=True)
                obs, reward, terminated, truncated, _ = self.eval_env.step(action)
                episode_reward += reward
                episode_length += 1
                done = terminated or truncated
            
            episode_rewards.append(episode_reward)
            episode_lengths.append(episode_length)
        
        return {
            'mean_reward': np.mean(episode_rewards),
            'std_reward': np.std(episode_rewards),
            'mean_length': np.mean(episode_lengths),
        }
    
    def save_checkpoint(self, path: str):
        """Save training checkpoint."""
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        self.agent.save(path)
