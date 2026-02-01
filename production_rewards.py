"""
Production Reward Functions for RL Trading

Focus: Engineering stability, smooth learning, capital preservation
NOT: Mathematical proofs or theoretical optimality

Design principles:
1. Bounded rewards (prevent Q-value explosion)
2. Smooth gradients (enable stable learning)
3. Risk penalties (preserve capital)
4. Anti-hacking mechanisms (prevent exploitation)
"""

import numpy as np
from typing import Dict, Optional
from dataclasses import dataclass


# ============================================================================
# Configuration
# ============================================================================

@dataclass
class RewardConfig:
    """Reward function configuration."""
    
    # Primary return component
    return_scale: float = 1.0
    use_log_returns: bool = True  # More stable than raw returns
    
    # Risk penalties
    volatility_penalty: float = 0.5
    drawdown_penalty: float = 1.0
    var_penalty: float = 0.3
    
    # Position penalties
    turnover_penalty: float = 0.1
    concentration_penalty: float = 0.2
    leverage_penalty: float = 0.5
    
    # Stability mechanisms
    reward_clip: float = 10.0  # Prevent extreme values
    reward_normalization: bool = True
    use_shaped_rewards: bool = True  # Intermediate rewards
    
    # Capital preservation
    bankruptcy_penalty: float = -100.0
    drawdown_threshold: float = 0.2  # Alert at 20% DD


# ============================================================================
# Main Reward Function
# ============================================================================

class ProductionRewardFunction:
    """
    Production-ready reward function with multiple components.
    
    Components:
        1. Primary: Portfolio returns (log or linear)
        2. Risk: Volatility, drawdown, VaR penalties
        3. Position: Turnover, concentration, leverage penalties
        4. Shaping: Intermediate rewards for stable learning
    
    Design goals:
        - Smooth learning: Bounded, normalized rewards
        - Risk control: Explicit penalties for volatility/drawdown
        - Capital preservation: Large penalty for bankruptcy
        - Anti-hacking: Multiple penalties prevent exploitation
    """
    
    def __init__(self, config: RewardConfig):
        self.config = config
        
        # Running statistics for normalization
        self.reward_mean = 0.0
        self.reward_std = 1.0
        self.reward_history = []
        
        # Track for shaped rewards
        self.prev_sharpe = 0.0
        self.step_count = 0
    
    def compute(
        self,
        portfolio_return: float,
        portfolio_value: float,
        prev_value: float,
        weights: np.ndarray,
        prev_weights: np.ndarray,
        state_info: Dict
    ) -> float:
        """
        Compute total reward.
        
        Args:
            portfolio_return: Current step return (%)
            portfolio_value: Current portfolio value
            prev_value: Previous portfolio value
            weights: Current portfolio weights
            prev_weights: Previous weights
            state_info: Dict with volatility, drawdown, etc.
        
        Returns:
            Total reward (float)
        """
        # 1. Primary return component
        return_reward = self._compute_return_reward(
            portfolio_return,
            portfolio_value,
            prev_value
        )
        
        # 2. Risk penalties
        risk_penalty = self._compute_risk_penalty(state_info)
        
        # 3. Position penalties
        position_penalty = self._compute_position_penalty(
            weights,
            prev_weights,
            state_info
        )
        
        # 4. Capital preservation
        capital_penalty = self._compute_capital_penalty(
            portfolio_value,
            state_info
        )
        
        # 5. Shaped rewards (optional)
        shaped_reward = 0.0
        if self.config.use_shaped_rewards:
            shaped_reward = self._compute_shaped_reward(state_info)
        
        # Combine all components
        total_reward = (
            return_reward
            - risk_penalty
            - position_penalty
            + capital_penalty  # Can be large negative
            + shaped_reward
        )
        
        # Apply stability mechanisms
        total_reward = self._stabilize_reward(total_reward)
        
        # Track for normalization
        self._update_statistics(total_reward)
        self.step_count += 1
        
        return total_reward
    
    # ------------------------------------------------------------------------
    # Primary Return Component
    # ------------------------------------------------------------------------
    
    def _compute_return_reward(
        self,
        portfolio_return: float,
        portfolio_value: float,
        prev_value: float
    ) -> float:
        """
        Primary reward: Portfolio returns.
        
        Engineering choices:
            - Log returns: Symmetric, additive (compound growth)
            - Scaled: Prevent dominating other components
            - Clipped: Prevent extreme outliers from destabilizing
        """
        if self.config.use_log_returns:
            # Log returns: r = log(V_t / V_{t-1})
            # Benefits:
            #   - Symmetric: log(2) = -log(0.5)
            #   - Additive: sum(log(r)) = log(product(r))
            #   - Bounded: Never goes to -inf for positive values
            if prev_value > 0:
                reward = np.log(portfolio_value / prev_value)
            else:
                reward = 0.0
        else:
            # Linear returns: r = (V_t - V_{t-1}) / V_{t-1}
            # Simpler but less stable
            reward = portfolio_return
        
        # Scale by coefficient
        reward *= self.config.return_scale
        
        return reward
    
    # ------------------------------------------------------------------------
    # Risk Penalties
    # ------------------------------------------------------------------------
    
    def _compute_risk_penalty(self, state_info: Dict) -> float:
        """
        Risk penalties: Volatility, drawdown, VaR.
        
        Engineering rationale:
            - Volatility: Penalize unstable strategies
            - Drawdown: Penalize capital loss
            - VaR: Penalize tail risk
        
        Why multiple risk measures?
            - Volatility alone can be gamed (low vol, high tail risk)
            - Drawdown alone can be gamed (many small losses)
            - VaR captures tail risk (99% safe, 1% catastrophic)
        """
        penalty = 0.0
        
        # 1. Volatility penalty
        volatility = state_info.get('rolling_volatility', 0.0)
        if volatility > 0:
            # Penalize high volatility (unstable strategies)
            penalty += self.config.volatility_penalty * volatility
        
        # 2. Drawdown penalty
        drawdown = abs(state_info.get('current_drawdown', 0.0))
        if drawdown > 0:
            # Non-linear penalty: sqrt(DD) to penalize large drawdowns more
            # sqrt prevents extreme penalties for temporary drawdowns
            penalty += self.config.drawdown_penalty * np.sqrt(drawdown)
        
        # 3. Value-at-Risk penalty
        var = abs(state_info.get('value_at_risk', 0.0))
        if var > 0:
            # Penalize high tail risk
            penalty += self.config.var_penalty * var
        
        return penalty
    
    # ------------------------------------------------------------------------
    # Position Penalties
    # ------------------------------------------------------------------------
    
    def _compute_position_penalty(
        self,
        weights: np.ndarray,
        prev_weights: np.ndarray,
        state_info: Dict
    ) -> float:
        """
        Position penalties: Turnover, concentration, leverage.
        
        Engineering rationale:
            - Turnover: Discourage excessive trading (costs, overfitting)
            - Concentration: Encourage diversification
            - Leverage: Prevent excessive risk-taking
        
        Anti-hacking:
            - Without turnover penalty: Agent trades every step
            - Without concentration penalty: Agent goes all-in on one asset
            - Without leverage penalty: Agent uses max leverage always
        """
        penalty = 0.0
        
        # 1. Turnover penalty (L1 norm of weight changes)
        turnover = np.sum(np.abs(weights - prev_weights))
        penalty += self.config.turnover_penalty * turnover
        
        # Why this helps:
        #   - Discourages overtrading
        #   - Encourages holding positions
        #   - More realistic (transaction costs are real)
        
        # 2. Concentration penalty (Herfindahl index)
        # H = sum(w_i^2), ranges from 1/n (equal) to 1 (all in one)
        herfindahl = np.sum(weights ** 2)
        n_assets = len(weights)
        
        # Normalize: 0 = perfectly diversified, 1 = fully concentrated
        normalized_concentration = (herfindahl - 1/n_assets) / (1 - 1/n_assets)
        penalty += self.config.concentration_penalty * normalized_concentration
        
        # Why this helps:
        #   - Encourages diversification
        #   - Prevents all-in on single asset
        #   - Reduces idiosyncratic risk
        
        # 3. Leverage penalty (exposure beyond 1.0)
        leverage = state_info.get('leverage', 1.0)
        if leverage > 1.0:
            # Quadratic penalty: penalize extreme leverage heavily
            excess_leverage = leverage - 1.0
            penalty += self.config.leverage_penalty * (excess_leverage ** 2)
        
        # Why quadratic:
        #   - 1.1x leverage: small penalty
        #   - 2.0x leverage: large penalty
        #   - 10x leverage: extreme penalty (prevents blow-up)
        
        return penalty
    
    # ------------------------------------------------------------------------
    # Capital Preservation
    # ------------------------------------------------------------------------
    
    def _compute_capital_penalty(
        self,
        portfolio_value: float,
        state_info: Dict
    ) -> float:
        """
        Capital preservation: Large penalties for catastrophic events.
        
        Engineering rationale:
            - Bankruptcy: Terminal, unrecoverable → Huge penalty
            - Large drawdown: Warning signal → Moderate penalty
        
        Why explicit penalties:
            - Without: Agent might take 1% chance of 100x return
            - With: Agent learns capital preservation is critical
        """
        penalty = 0.0
        
        # 1. Bankruptcy penalty (portfolio value <= 0)
        if portfolio_value <= 0:
            return self.config.bankruptcy_penalty  # E.g., -100
        
        # 2. Large drawdown warning
        drawdown = abs(state_info.get('current_drawdown', 0.0))
        if drawdown > self.config.drawdown_threshold:
            # Exponential penalty beyond threshold
            excess_dd = drawdown - self.config.drawdown_threshold
            penalty -= 10.0 * (excess_dd ** 2)
        
        return penalty
    
    # ------------------------------------------------------------------------
    # Shaped Rewards (Intermediate Signals)
    # ------------------------------------------------------------------------
    
    def _compute_shaped_reward(self, state_info: Dict) -> float:
        """
        Shaped rewards: Intermediate signals to guide learning.
        
        Engineering rationale:
            - Sparse rewards (only at episode end) → Slow learning
            - Dense rewards (every step) → Faster convergence
        
        Example shaped rewards:
            - Sharpe ratio improvement: Encourage risk-adjusted returns
            - Portfolio efficiency: Reward better diversification
        """
        shaped = 0.0
        
        # 1. Sharpe ratio improvement reward
        current_sharpe = state_info.get('sharpe_ratio', 0.0)
        sharpe_improvement = current_sharpe - self.prev_sharpe
        
        # Small reward for improving Sharpe
        if sharpe_improvement > 0:
            shaped += 0.1 * sharpe_improvement
        
        self.prev_sharpe = current_sharpe
        
        # 2. Portfolio efficiency reward (moving toward efficient frontier)
        # Reward = Return / Volatility (if vol > 0)
        volatility = state_info.get('rolling_volatility', 0.0)
        if volatility > 1e-6:
            efficiency = state_info.get('total_return', 0.0) / volatility
            shaped += 0.05 * efficiency
        
        return shaped
    
    # ------------------------------------------------------------------------
    # Stability Mechanisms
    # ------------------------------------------------------------------------
    
    def _stabilize_reward(self, reward: float) -> float:
        """
        Apply stability mechanisms to prevent training instability.
        
        Mechanisms:
            1. Clipping: Prevent extreme outliers
            2. Normalization: Zero-mean, unit variance
        
        Why this matters:
            - Unbounded rewards → Q-value explosion
            - High variance → Unstable gradients
            - Outliers → Policy collapse
        """
        # 1. Clip extreme values
        reward = np.clip(reward, -self.config.reward_clip, self.config.reward_clip)
        
        # 2. Normalize (if enabled and have sufficient data)
        if self.config.reward_normalization and len(self.reward_history) > 100:
            reward = (reward - self.reward_mean) / (self.reward_std + 1e-8)
        
        return reward
    
    def _update_statistics(self, reward: float):
        """Update running statistics for normalization."""
        self.reward_history.append(reward)
        
        # Keep only recent history (moving window)
        if len(self.reward_history) > 1000:
            self.reward_history = self.reward_history[-1000:]
        
        # Update mean and std
        if len(self.reward_history) > 10:
            self.reward_mean = np.mean(self.reward_history)
            self.reward_std = np.std(self.reward_history)


# ============================================================================
# Simplified Reward Functions (for comparison)
# ============================================================================

class SimpleReturnReward:
    """Baseline: Simple returns (for ablation studies)."""
    
    def compute(self, portfolio_return: float, **kwargs) -> float:
        return portfolio_return


class SharpeReward:
    """Sharpe-optimized reward."""
    
    def __init__(self, lookback: int = 20):
        self.lookback = lookback
        self.returns_history = []
    
    def compute(self, portfolio_return: float, **kwargs) -> float:
        self.returns_history.append(portfolio_return)
        
        if len(self.returns_history) < self.lookback:
            return portfolio_return
        
        recent = np.array(self.returns_history[-self.lookback:])
        mean_return = np.mean(recent)
        std_return = np.std(recent)
        
        if std_return > 1e-8:
            sharpe = mean_return / std_return
            return sharpe * np.sqrt(252)  # Annualized
        else:
            return mean_return


# ============================================================================
# Example Usage & Testing
# ============================================================================

def test_reward_function():
    """Test reward function with realistic scenarios."""
    
    config = RewardConfig(
        return_scale=1.0,
        volatility_penalty=0.5,
        drawdown_penalty=1.0,
        turnover_penalty=0.1,
    )
    
    reward_fn = ProductionRewardFunction(config)
    
    print("="*60)
    print("Testing Production Reward Function")
    print("="*60)
    
    # Scenario 1: Small positive return, low volatility
    print("\n1. GOOD TRADE: +1% return, low vol, low turnover")
    reward = reward_fn.compute(
        portfolio_return=0.01,
        portfolio_value=101_000,
        prev_value=100_000,
        weights=np.array([0.33, 0.33, 0.34]),
        prev_weights=np.array([0.32, 0.33, 0.35]),
        state_info={
            'rolling_volatility': 0.01,
            'current_drawdown': 0.0,
            'value_at_risk': 0.02,
            'leverage': 1.0,
            'sharpe_ratio': 1.5,
            'total_return': 0.01,
        }
    )
    print(f"  Reward: {reward:.4f}")
    
    # Scenario 2: Large return, high volatility (risky)
    print("\n2. RISKY TRADE: +5% return but 10% volatility")
    reward = reward_fn.compute(
        portfolio_return=0.05,
        portfolio_value=105_000,
        prev_value=100_000,
        weights=np.array([0.9, 0.05, 0.05]),  # Concentrated
        prev_weights=np.array([0.33, 0.33, 0.34]),  # High turnover
        state_info={
            'rolling_volatility': 0.10,  # High vol
            'current_drawdown': 0.0,
            'value_at_risk': 0.15,
            'leverage': 1.0,
            'sharpe_ratio': 0.5,
            'total_return': 0.05,
        }
    )
    print(f"  Reward: {reward:.4f} (penalized for risk & concentration)")
    
    # Scenario 3: Loss with drawdown
    print("\n3. BAD TRADE: -2% return, in drawdown")
    reward = reward_fn.compute(
        portfolio_return=-0.02,
        portfolio_value=98_000,
        prev_value=100_000,
        weights=np.array([0.33, 0.33, 0.34]),
        prev_weights=np.array([0.33, 0.33, 0.34]),
        state_info={
            'rolling_volatility': 0.02,
            'current_drawdown': -0.05,  # 5% drawdown
            'value_at_risk': 0.03,
            'leverage': 1.0,
            'sharpe_ratio': 0.2,
            'total_return': -0.02,
        }
    )
    print(f"  Reward: {reward:.4f}")
    
    # Scenario 4: Excessive trading
    print("\n4. OVERTRADING: Frequent rebalancing")
    reward = reward_fn.compute(
        portfolio_return=0.001,
        portfolio_value=100_100,
        prev_value=100_000,
        weights=np.array([0.1, 0.4, 0.5]),
        prev_weights=np.array([0.5, 0.2, 0.3]),  # Large weight changes
        state_info={
            'rolling_volatility': 0.01,
            'current_drawdown': 0.0,
            'value_at_risk': 0.02,
            'leverage': 1.0,
            'sharpe_ratio': 1.0,
            'total_return': 0.001,
        }
    )
    print(f"  Reward: {reward:.4f} (penalized for turnover)")
    
    print("\n" + "="*60)
    print("Testing complete!")
    print("="*60)


if __name__ == "__main__":
    test_reward_function()
