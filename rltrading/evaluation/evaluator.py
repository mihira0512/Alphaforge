"""Agent evaluation."""

import numpy as np


class Evaluator:
    """Evaluate trading agent performance."""
    
    def __init__(self, env):
        self.env = env
    
    def evaluate_agent(self, agent, n_episodes: int = 10):
        """Run evaluation episodes."""
        episode_rewards = []
        
        for _ in range(n_episodes):
            obs, _ = self.env.reset()
            done = False
            total_reward = 0
            
            while not done:
                action, _ = agent.predict(obs, deterministic=True)
                obs, reward, terminated, truncated, _ = self.env.step(action)
                total_reward += reward
                done = terminated or truncated
            
            episode_rewards.append(total_reward)
        
        return {
            'mean_reward': np.mean(episode_rewards),
            'std_reward': np.std(episode_rewards),
        }
