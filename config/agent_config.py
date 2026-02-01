"""
Agent Configuration

Defines all hyperparameters for the PPO agent including:
- Network architecture
- Learning parameters
- Training settings
"""

from dataclasses import dataclass, field
from typing import List, Dict, Any, Optional


@dataclass
class AgentConfig:
    """Configuration for the PPO trading agent."""
    
    # Algorithm
    algorithm: str = "PPO"
    
    # Policy network
    policy: str = "MlpPolicy"  # Multi-layer perceptron for continuous actions
    net_arch: List[int] = field(default_factory=lambda: [256, 256])  # Hidden layer sizes
    activation_fn: str = "relu"  # "relu", "tanh", "elu"
    
    # Learning rate
    learning_rate: float = 3e-4  # Standard for PPO
    lr_schedule: str = "constant"  # "constant", "linear", "exponential"
    
    # PPO-specific hyperparameters
    n_steps: int = 2048  # Steps to collect before policy update
    batch_size: int = 64  # Minibatch size for SGD
    n_epochs: int = 10  # Number of epochs per update
    gamma: float = 0.99  # Discount factor
    gae_lambda: float = 0.95  # GAE (Generalized Advantage Estimation) parameter
    clip_range: float = 0.2  # PPO clipping parameter
    clip_range_vf: Optional[float] = None  # Value function clipping (None = same as clip_range)
    
    # Entropy regularization
    ent_coef: float = 0.0  # Entropy coefficient (can increase for more exploration)
    
    # Value function coefficient
    vf_coef: float = 0.5  # Value function loss coefficient
    
    # Gradient clipping
    max_grad_norm: float = 0.5
    
    # Training parameters
    total_timesteps: int = 500_000  # Total training timesteps
    eval_freq: int = 10_000  # Evaluate every N timesteps
    n_eval_episodes: int = 10  # Number of episodes for evaluation
    
    # Logging
    log_interval: int = 1  # Log every N updates
    tensorboard_log: str = "./logs/tensorboard"
    
    # Checkpointing
    save_freq: int = 50_000  # Save model every N timesteps
    checkpoint_dir: str = "./models/checkpoints"
    
    # Reproducibility
    seed: Optional[int] = 42
    
    # Device
    device: str = "auto"  # "auto", "cpu", "cuda"
    
    def __post_init__(self):
        """Validate configuration."""
        assert self.algorithm == "PPO", "Currently only PPO is supported"
        assert self.learning_rate > 0, "Learning rate must be positive"
        assert self.n_steps > 0, "n_steps must be positive"
        assert self.batch_size > 0 and self.batch_size <= self.n_steps, \
            "batch_size must be positive and <= n_steps"
        assert 0 <= self.gamma <= 1, "gamma must be in [0, 1]"
        assert 0 <= self.gae_lambda <= 1, "gae_lambda must be in [0, 1]"
        assert self.clip_range > 0, "clip_range must be positive"
        assert len(self.net_arch) > 0, "net_arch must have at least one layer"
        
    def to_sb3_kwargs(self) -> Dict[str, Any]:
        """Convert to Stable-Baselines3 PPO kwargs."""
        return {
            "policy": self.policy,
            "learning_rate": self.learning_rate,
            "n_steps": self.n_steps,
            "batch_size": self.batch_size,
            "n_epochs": self.n_epochs,
            "gamma": self.gamma,
            "gae_lambda": self.gae_lambda,
            "clip_range": self.clip_range,
            "clip_range_vf": self.clip_range_vf,
            "ent_coef": self.ent_coef,
            "vf_coef": self.vf_coef,
            "max_grad_norm": self.max_grad_norm,
            "tensorboard_log": self.tensorboard_log,
            "seed": self.seed,
            "device": self.device,
            "verbose": 1,
            "policy_kwargs": {
                "net_arch": self.net_arch,
                "activation_fn": self._get_activation_fn(),
            },
        }
    
    def _get_activation_fn(self):
        """Get activation function from string."""
        import torch.nn as nn
        activation_map = {
            "relu": nn.ReLU,
            "tanh": nn.Tanh,
            "elu": nn.ELU,
            "leaky_relu": nn.LeakyReLU,
        }
        return activation_map.get(self.activation_fn, nn.ReLU)


# Predefined configurations

DEFAULT_CONFIG = AgentConfig()

# More conservative for financial applications
CONSERVATIVE_CONFIG = AgentConfig(
    learning_rate=1e-4,
    n_steps=4096,
    batch_size=128,
    ent_coef=0.01,  # Slight exploration bonus
)

# Larger network for complex environments
LARGE_NETWORK_CONFIG = AgentConfig(
    net_arch=[512, 512, 256],
    learning_rate=1e-4,
    n_steps=4096,
)

# Fast training for debugging
DEBUG_CONFIG = AgentConfig(
    total_timesteps=10_000,
    eval_freq=2_000,
    save_freq=5_000,
    n_steps=512,
    batch_size=64,
)
