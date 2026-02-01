"""RLTrading - Production RL trading system."""

__version__ = "1.0.0"

# Core exports
from rltrading.env import TradingEnv, TradingEnvConfig, ProductionRewardFunction
from rltrading.agents import PPOAgent
from rltrading.training import Trainer
from rltrading.data import load_market_data, split_data

__all__ = [
    'TradingEnv',
    'TradingEnvConfig',
    'ProductionRewardFunction',
    'PPOAgent',
    'Trainer',
    'load_market_data',
    'split_data',
]
