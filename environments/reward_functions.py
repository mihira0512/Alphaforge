"""
Reward Functions for Trading Environment

Implements various reward formulations:
1. Baseline: Portfolio log returns minus transaction costs
2. Volatility-penalized: Returns minus volatility penalty
3. Drawdown-penalized: Returns minus drawdown penalty
4. CVaR-penalized: Returns minus CVaR penalty (stretch goal)

All reward functions maintain financial rigor and mathematical correctness.
"""

import numpy as np
from abc import ABC, abstractmethod
from typing import Dict, Optional
import warnings


class RewardFunction(ABC):
    """Abstract base class for reward functions."""
    
    @abstractmethod
    def compute(
        self,
        portfolio_return: float,
        portfolio_value: float,
        transaction_cost: float,
        state_info: Dict
    ) -> float:
        """
        Compute reward given portfolio state and action.
        
        Args:
            portfolio_return: Portfolio log return for this step
            portfolio_value: Current portfolio value
            transaction_cost: Transaction cost incurred
            state_info: Additional state information (volatility, drawdown, etc.)
            
        Returns:
            Scalar reward value
        """
        pass
    
    @abstractmethod
    def get_name(self) -> str:
        """Return reward function name for logging."""
        pass


class BaselineReward(RewardFunction):
    """
    Baseline reward: Portfolio log returns minus transaction costs.
    
    r_t = log(V_{t+1} / V_t) - κ ||Δw||_1
    
    where:
    - V_t is portfolio value at time t
    - κ is the transaction cost coefficient
    - ||Δw||_1 is the L1 norm of portfolio weight changes
    """
    
    def __init__(self):
        super().__init__()
    
    def compute(
        self,
        portfolio_return: float,
        portfolio_value: float,
        transaction_cost: float,
        state_info: Dict
    ) -> float:
        """
        Simple return-based reward.
        
        Returns portfolio log return minus transaction costs.
        """
        return portfolio_return - transaction_cost
    
    def get_name(self) -> str:
        return "baseline"


class VolatilityPenalizedReward(RewardFunction):
    """
    Volatility-penalized reward.
    
    r_t = portfolio_return - λ_σ · σ_t
    
    where:
    - σ_t is the rolling portfolio volatility
    - λ_σ is the penalty coefficient (controls risk aversion)
    
    Encourages lower-volatility strategies.
    """
    
    def __init__(self, penalty_coef: float = 0.5):
        """
        Args:
            penalty_coef: Volatility penalty coefficient (λ_σ). Higher values
                         induce greater risk aversion.
        """
        super().__init__()
        self.penalty_coef = penalty_coef
        
        if penalty_coef < 0:
            raise ValueError("Penalty coefficient must be non-negative")
    
    def compute(
        self,
        portfolio_return: float,
        portfolio_value: float,
        transaction_cost: float,
        state_info: Dict
    ) -> float:
        """
        Return minus volatility penalty.
        
        Requires 'rolling_volatility' in state_info.
        """
        rolling_vol = state_info.get('rolling_volatility', 0.0)
        
        # Reward = return - transaction cost - volatility penalty
        base_reward = portfolio_return - transaction_cost
        volatility_penalty = self.penalty_coef * rolling_vol
        
        return base_reward - volatility_penalty
    
    def get_name(self) -> str:
        return f"volatility_penalty_{self.penalty_coef}"


class DrawdownPenalizedReward(RewardFunction):
    """
    Drawdown-penalized reward.
    
    r_t = portfolio_return - λ_dd · DD_t
    
    where:
    - DD_t = (V_max - V_t) / V_max is the current drawdown
    - V_max = max(V_0, ..., V_t) is the running maximum portfolio value
    - λ_dd is the penalty coefficient
    
    Encourages strategies that avoid large drawdowns.
    """
    
    def __init__(self, penalty_coef: float = 0.3):
        """
        Args:
            penalty_coef: Drawdown penalty coefficient (λ_dd).
        """
        super().__init__()
        self.penalty_coef = penalty_coef
        
        if penalty_coef < 0:
            raise ValueError("Penalty coefficient must be non-negative")
    
    def compute(
        self,
        portfolio_return: float,
        portfolio_value: float,
        transaction_cost: float,
        state_info: Dict
    ) -> float:
        """
        Return minus drawdown penalty.
        
        Requires 'current_drawdown' in state_info.
        """
        current_drawdown = state_info.get('current_drawdown', 0.0)
        
        # Drawdown should be non-positive (0 to -1)
        # Convert to positive penalty
        drawdown_penalty = self.penalty_coef * abs(current_drawdown)
        
        base_reward = portfolio_return - transaction_cost
        
        return base_reward - drawdown_penalty
    
    def get_name(self) -> str:
        return f"drawdown_penalty_{self.penalty_coef}"


class CVaRPenalizedReward(RewardFunction):
    """
    Conditional Value-at-Risk (CVaR) penalized reward.
    
    r_t = portfolio_return - λ_CVaR · CVaR_α(R_{t-T:t})
    
    where:
    - CVaR_α is the Conditional Value-at-Risk at confidence level α
    - R_{t-T:t} are recent portfolio returns
    - λ_CVaR is the penalty coefficient
    
    CVaR represents the expected loss in the worst (1-α)% of cases.
    More sophisticated risk measure than volatility.
    """
    
    def __init__(
        self,
        penalty_coef: float = 1.0,
        alpha: float = 0.05,
        lookback: int = 20
    ):
        """
        Args:
            penalty_coef: CVaR penalty coefficient (λ_CVaR)
            alpha: Confidence level (e.g., 0.05 for 95% CVaR)
            lookback: Number of periods for CVaR estimation
        """
        super().__init__()
        self.penalty_coef = penalty_coef
        self.alpha = alpha
        self.lookback = lookback
        
        if not 0 < alpha < 0.5:
            raise ValueError("Alpha should be between 0 and 0.5 (typically 0.01 to 0.1)")
        
        if lookback < 10:
            warnings.warn(f"CVaR lookback of {lookback} may be too short for reliable estimates")
    
    def compute(
        self,
        portfolio_return: float,
        portfolio_value: float,
        transaction_cost: float,
        state_info: Dict
    ) -> float:
        """
        Return minus CVaR penalty.
        
        Requires 'recent_returns' (array) in state_info.
        """
        recent_returns = state_info.get('recent_returns', np.array([]))
        
        if len(recent_returns) < self.lookback:
            # Insufficient data for CVaR calculation
            # Fall back to baseline reward
            return portfolio_return - transaction_cost
        
        # Compute CVaR
        cvar = self.compute_cvar(recent_returns[-self.lookback:])
        
        # CVaR of losses (negative returns)
        # More negative CVaR = higher expected loss in tail
        cvar_penalty = self.penalty_coef * abs(cvar)
        
        base_reward = portfolio_return - transaction_cost
        
        return base_reward - cvar_penalty
    
    def compute_cvar(self, returns: np.ndarray) -> float:
        """
        Compute CVaR (Expected Shortfall) for given returns.
        
        CVaR_α(R) = E[R | R ≤ VaR_α(R)]
        
        where VaR_α is the Value-at-Risk at level α.
        """
        if len(returns) == 0:
            return 0.0
        
        # Sort returns in ascending order
        sorted_returns = np.sort(returns)
        
        # Find VaR (α-quantile)
        var_idx = int(np.ceil(len(sorted_returns) * self.alpha))
        var_idx = max(1, var_idx)  # At least 1 sample
        
        # CVaR is the mean of returns below VaR
        tail_returns = sorted_returns[:var_idx]
        cvar = np.mean(tail_returns)
        
        return cvar
    
    def get_name(self) -> str:
        return f"cvar_penalty_{self.penalty_coef}_alpha_{self.alpha}"


# Factory function for creating reward functions
def create_reward_function(
    reward_type: str,
    penalty_coef: float = 0.5,
    **kwargs
) -> RewardFunction:
    """
    Factory function to create reward functions.
    
    Args:
        reward_type: Type of reward ("baseline", "volatility", "drawdown", "cvar")
        penalty_coef: Penalty coefficient for risk-aware rewards
        **kwargs: Additional parameters for specific reward types
        
    Returns:
        RewardFunction instance
        
    Examples:
        >>> reward_fn = create_reward_function("baseline")
        >>> reward_fn = create_reward_function("volatility", penalty_coef=0.5)
        >>> reward_fn = create_reward_function("drawdown", penalty_coef=0.3)
        >>> reward_fn = create_reward_function("cvar", penalty_coef=1.0, alpha=0.05)
    """
    reward_type = reward_type.lower()
    
    if reward_type == "baseline":
        return BaselineReward()
    
    elif reward_type == "volatility":
        return VolatilityPenalizedReward(penalty_coef=penalty_coef)
    
    elif reward_type == "drawdown":
        return DrawdownPenalizedReward(penalty_coef=penalty_coef)
    
    elif reward_type == "cvar":
        alpha = kwargs.get('alpha', 0.05)
        lookback = kwargs.get('lookback', 20)
        return CVaRPenalizedReward(
            penalty_coef=penalty_coef,
            alpha=alpha,
            lookback=lookback
        )
    
    else:
        raise ValueError(
            f"Unknown reward type: {reward_type}. "
            f"Must be one of: baseline, volatility, drawdown, cvar"
        )
