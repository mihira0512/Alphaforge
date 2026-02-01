"""Configuration loader and validator for experiments."""

import yaml
from pathlib import Path
from dataclasses import dataclass, field, asdict
from typing import List, Optional, Dict, Any


@dataclass
class ExperimentConfig:
    """Experiment metadata."""
    name: str
    description: str = ""
    seed: int = 42
    output_dir: str = "./runs/experiment"
    tags: List[str] = field(default_factory=list)


@dataclass
class EnvironmentConfig:
    """Environment configuration."""
    type: str = "multi_asset"
    n_assets: int = 5
    initial_capital: float = 100_000.0
    
    # Risk constraints
    max_position_per_asset: float = 0.3
    min_cash_fraction: float = 0.05
    max_leverage: float = 1.0
    
    # Transaction costs
    commission: float = 0.001
    slippage: float = 0.0005
    
    # Reward penalties
    volatility_penalty: float = 0.5
    turnover_penalty: float = 0.1
    concentration_penalty: float = 0.2
    drawdown_penalty: float = 10.0
    drawdown_threshold: float = 0.2
    
    # State
    state_features_per_asset: int = 10
    normalize_observations: bool = True


@dataclass
class DataConfig:
    """Data configuration."""
    symbols: List[str] = field(default_factory=lambda: ["SPY", "QQQ", "TLT", "GLD", "IWM"])
    start_date: str = "2020-01-01"
    end_date: str = "2023-12-31"
    train_ratio: float = 0.7
    val_ratio: float = 0.15
    test_ratio: float = 0.15


@dataclass
class AgentConfig:
    """SAC agent configuration."""
    algorithm: str = "SAC"
    learning_rate: float = 0.0003
    buffer_size: int = 100_000
    learning_starts: int = 1000
    batch_size: int = 256
    train_freq: int = 1
    gradient_steps: int = 1
    gamma: float = 0.99
    tau: float = 0.005
    ent_coef: str = "auto"
    target_entropy: str = "auto"
    policy_kwargs: Dict[str, Any] = field(default_factory=lambda: {"net_arch": [512, 512]})


@dataclass
class TrainingConfig:
    """Training configuration."""
    total_timesteps: int = 500_000
    eval_freq: int = 10_000
    n_eval_episodes: int = 5
    save_freq: int = 20_000
    save_best_only: bool = True
    log_interval: int = 10
    tensorboard_log: bool = True
    csv_log: bool = True


class ConfigLoader:
    """Load and validate experiment configuration."""
    
    @staticmethod
    def load(config_path: str):
        """
        Load configuration from YAML file.
        
        Returns:
            Tuple of (ExperimentConfig, EnvironmentConfig, DataConfig, AgentConfig, TrainingConfig)
        """
        config_path = Path(config_path)
        
        if not config_path.exists():
            raise FileNotFoundError(f"Config file not found: {config_path}")
        
        with open(config_path, 'r') as f:
            config_dict = yaml.safe_load(f)
        
        # Parse each section
        exp_config = ExperimentConfig(**config_dict.get('experiment', {}))
        env_config = EnvironmentConfig(**config_dict.get('environment', {}))
        data_config = DataConfig(**config_dict.get('data', {}))
        agent_config = AgentConfig(**config_dict.get('agent', {}))
        train_config = TrainingConfig(**config_dict.get('training', {}))
        
        # Validate
        ConfigLoader._validate(exp_config, env_config, data_config, agent_config, train_config)
        
        return exp_config, env_config, data_config, agent_config, train_config
    
    @staticmethod
    def _validate(exp_cfg, env_cfg, data_cfg, agent_cfg, train_cfg):
        """Validate configuration constraints."""
        
        # Environment
        assert env_cfg.n_assets > 0, "n_assets must be positive"
        assert 0 < env_cfg.max_position_per_asset <= 1, "max_position_per_asset must be in (0, 1]"
        assert 0 <= env_cfg.min_cash_fraction < 1, "min_cash_fraction must be in [0, 1)"
        assert env_cfg.max_leverage > 0, "max_leverage must be positive"
        
        # Data
        assert len(data_cfg.symbols) >= env_cfg.n_assets, "Not enough symbols for n_assets"
        assert abs(data_cfg.train_ratio + data_cfg.val_ratio + data_cfg.test_ratio - 1.0) < 0.01, \
            "Data split ratios must sum to 1"
        
        # Agent
        assert agent_cfg.buffer_size > 0, "buffer_size must be positive"
        assert agent_cfg.batch_size > 0, "batch_size must be positive"
        assert 0 < agent_cfg.gamma <= 1, "gamma must be in (0, 1]"
        
        # Training
        assert train_cfg.total_timesteps > 0, "total_timesteps must be positive"
    
    @staticmethod
    def save(config_path: str, exp_cfg, env_cfg, data_cfg, agent_cfg, train_cfg):
        """Save configuration to YAML file."""
        config_dict = {
            'experiment': asdict(exp_cfg),
            'environment': asdict(env_cfg),
            'data': asdict(data_cfg),
            'agent': asdict(agent_cfg),
            'training': asdict(train_cfg),
        }
        
        with open(config_path, 'w') as f:
            yaml.dump(config_dict, f, default_flow_style=False, sort_keys=False)
