"""
Experiment Configuration

Combines environment and agent configurations for complete experiment setup.
"""

from dataclasses import dataclass, field
from typing import Optional, Dict, Any
import yaml
from pathlib import Path

from .env_config import EnvironmentConfig
from .agent_config import AgentConfig


@dataclass
class ExperimentConfig:
    """Complete experiment configuration."""
    
    # Experiment metadata
    experiment_name: str = "baseline_trading"
    description: str = "Baseline return-maximization agent"
    
    # Component configurations
    env_config: EnvironmentConfig = field(default_factory=EnvironmentConfig)
    agent_config: AgentConfig = field(default_factory=AgentConfig)
    
    # Evaluation parameters
    use_walk_forward: bool = True  # Use walk-forward evaluation
    walk_forward_train_window: int = 252 * 3  # 3 years
    walk_forward_test_window: int = 252  # 1 year
    walk_forward_step_size: int = 63  # Quarter (approx 3 months)
    
    # Output directories
    results_dir: str = "./results"
    models_dir: str = "./models"
    logs_dir: str = "./logs"
    
    # Reproducibility
    random_seed: Optional[int] = 42
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary for serialization."""
        return {
            "experiment_name": self.experiment_name,
            "description": self.description,
            "env_config": self.env_config.__dict__,
            "agent_config": self.agent_config.__dict__,
            "evaluation": {
                "use_walk_forward": self.use_walk_forward,
                "walk_forward_train_window": self.walk_forward_train_window,
                "walk_forward_test_window": self.walk_forward_test_window,
                "walk_forward_step_size": self.walk_forward_step_size,
            },
            "output": {
                "results_dir": self.results_dir,
                "models_dir": self.models_dir,
                "logs_dir": self.logs_dir,
            },
            "random_seed": self.random_seed,
        }
    
    def save(self, path: str):
        """Save configuration to YAML file."""
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        with open(path, 'w') as f:
            yaml.dump(self.to_dict(), f, default_flow_style=False, sort_keys=False)
    
    @classmethod
    def load(cls, path: str) -> 'ExperimentConfig':
        """Load configuration from YAML file."""
        with open(path, 'r') as f:
            data = yaml.safe_load(f)
        
        # Reconstruct nested configs
        env_config = EnvironmentConfig(**data['env_config'])
        agent_config = AgentConfig(**data['agent_config'])
        
        return cls(
            experiment_name=data['experiment_name'],
            description=data['description'],
            env_config=env_config,
            agent_config=agent_config,
            use_walk_forward=data['evaluation']['use_walk_forward'],
            walk_forward_train_window=data['evaluation']['walk_forward_train_window'],
            walk_forward_test_window=data['evaluation']['walk_forward_test_window'],
            walk_forward_step_size=data['evaluation']['walk_forward_step_size'],
            results_dir=data['output']['results_dir'],
            models_dir=data['output']['models_dir'],
            logs_dir=data['output']['logs_dir'],
            random_seed=data.get('random_seed'),
        )


# Predefined experiment configurations

BASELINE_EXPERIMENT = ExperimentConfig(
    experiment_name="baseline_return_maximization",
    description="Baseline PPO agent with return-only reward",
    env_config=EnvironmentConfig(reward_type="baseline"),
)

VOLATILITY_PENALTY_EXPERIMENT = ExperimentConfig(
    experiment_name="volatility_penalized",
    description="PPO agent with volatility-penalized reward (λ=0.5)",
    env_config=EnvironmentConfig(
        reward_type="volatility",
        risk_penalty_coef=0.5,
    ),
)

DRAWDOWN_PENALTY_EXPERIMENT = ExperimentConfig(
    experiment_name="drawdown_penalized",
    description="PPO agent with drawdown-penalized reward (λ=0.3)",
    env_config=EnvironmentConfig(
        reward_type="drawdown",
        risk_penalty_coef=0.3,
    ),
)

CVAR_PENALTY_EXPERIMENT = ExperimentConfig(
    experiment_name="cvar_penalized",
    description="PPO agent with CVaR-penalized reward (λ=1.0)",
    env_config=EnvironmentConfig(
        reward_type="cvar",
        risk_penalty_coef=1.0,
        cvar_alpha=0.05,
    ),
)
