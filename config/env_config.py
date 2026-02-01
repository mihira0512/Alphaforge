"""
Environment Configuration

Defines all hyperparameters for the trading environment including:
- Asset universe
- Episode parameters
- Transaction costs
- State representation
- Risk penalty settings
"""

from dataclasses import dataclass, field
from typing import List, Optional


@dataclass
class EnvironmentConfig:
    """Configuration for the trading environment."""
    
    # Asset universe
    tickers: List[str] = field(default_factory=lambda: ["SPY", "TLT", "GLD"])
    
    # Time period
    start_date: str = "2015-01-01"
    end_date: str = "2023-12-31"
    
    # Episode parameters
    episode_length: int = 252  # Trading days per episode (1 year)
    
    # Initial capital
    initial_capital: float = 100_000.0
    
    # Transaction costs
    transaction_cost_pct: float = 0.001  # 10 basis points (0.1%)
    slippage_pct: float = 0.0005  # 5 basis points (0.05%)
    
    # State representation
    lookback_window: int = 20  # Days for rolling statistics
    use_technical_indicators: bool = True
    normalize_features: bool = True
    
    # Technical indicators to include
    technical_indicators: List[str] = field(default_factory=lambda: [
        "rsi",      # Relative Strength Index
        "macd",     # Moving Average Convergence Divergence
        "bbands",   # Bollinger Bands
    ])
    
    # Reward function configuration
    reward_type: str = "baseline"  # "baseline", "volatility", "drawdown", "cvar"
    risk_penalty_coef: float = 0.5  # λ in risk-aware reward formulations
    
    # CVaR-specific parameters (if reward_type == "cvar")
    cvar_alpha: float = 0.05  # Confidence level (95% CVaR)
    cvar_lookback: int = 20  # Days for CVaR computation
    
    # Reproducibility
    seed: Optional[int] = 42
    
    # Data split ratios
    train_ratio: float = 0.7
    val_ratio: float = 0.15
    test_ratio: float = 0.15
    
    def __post_init__(self):
        """Validate configuration."""
        assert len(self.tickers) > 0, "Must specify at least one ticker"
        assert self.episode_length > 0, "Episode length must be positive"
        assert 0.0 <= self.transaction_cost_pct <= 0.1, "Transaction cost must be in [0, 10%]"
        assert self.train_ratio + self.val_ratio + self.test_ratio == 1.0, \
            "Data split ratios must sum to 1.0"
        assert self.reward_type in ["baseline", "volatility", "drawdown", "cvar"], \
            f"Invalid reward type: {self.reward_type}"
        assert self.lookback_window > 0, "Lookback window must be positive"
        
    @property
    def n_assets(self) -> int:
        """Number of assets in the universe."""
        return len(self.tickers)
    
    @property
    def total_transaction_cost(self) -> float:
        """Total transaction cost including slippage."""
        return self.transaction_cost_pct + self.slippage_pct


# Predefined configurations for common use cases

DEFAULT_CONFIG = EnvironmentConfig()

DIVERSIFIED_PORTFOLIO_CONFIG = EnvironmentConfig(
    tickers=["SPY", "QQQ", "IWM", "TLT", "GLD", "SLV"],  # Stocks, bonds, commodities
    reward_type="baseline",
)

VOLATILITY_AWARE_CONFIG = EnvironmentConfig(
    tickers=["SPY", "TLT", "GLD"],
    reward_type="volatility",
    risk_penalty_coef=0.5,
)

DRAWDOWN_AWARE_CONFIG = EnvironmentConfig(
    tickers=["SPY", "TLT", "GLD"],
    reward_type="drawdown",
    risk_penalty_coef=0.3,
)

CVAR_AWARE_CONFIG = EnvironmentConfig(
    tickers=["SPY", "TLT", "GLD"],
    reward_type="cvar",
    risk_penalty_coef=1.0,
    cvar_alpha=0.05,
)
