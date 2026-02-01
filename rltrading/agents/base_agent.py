"""Base agent interface."""

from abc import ABC, abstractmethod
import numpy as np


class BaseAgent(ABC):
    """Base class for all trading agents."""
    
    def __init__(self, env, **kwargs):
        self.env = env
    
    @abstractmethod
    def train(self, total_timesteps: int):
        """Train the agent."""
        pass
    
    @abstractmethod
    def predict(self, observation: np.ndarray, deterministic: bool = True):
        """Predict action from observation."""
        pass
    
    @abstractmethod
    def save(self, path: str):
        """Save model to disk."""
        pass
    
    @abstractmethod
    def load(self, path: str):
        """Load model from disk."""
        pass
