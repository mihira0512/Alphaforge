"""Stability monitoring and failure detection for SAC training."""

import numpy as np
from typing import Optional, Dict, List
from collections import deque


class StabilityMonitor:
    """
    Monitor SAC training stability and detect common failure patterns.
    
    Monitors:
    - Q-value explosion
    - Entropy collapse  
    - Degenerate actions
    - Loss divergence
    - Portfolio churn spikes
    """
    
    def __init__(self, config: Optional[Dict] = None):
        """
        Initialize stability monitor.
        
        Args:
            config: Configuration dict with thresholds
        """
        config = config or {}
        
        # Thresholds
        self.q_explosion_threshold = config.get('q_explosion_threshold', 1000.0)
        self.entropy_collapse_threshold = config.get('entropy_collapse_threshold', 0.01)
        self.degenerate_action_threshold = config.get('degenerate_action_threshold', 0.05)
        self.loss_window = config.get('loss_divergence_window', 100)
        self.churn_spike_multiplier = config.get('churn_spike_multiplier', 3.0)
        
        # History for tracking
        self.warnings = []
        self.recent_losses = deque(maxlen=self.loss_window)
        self.turnover_history = deque(maxlen=100)
    
    def check_all(
        self,
        mean_q: float,
        alpha: float,
        weight_std: float,
        actor_loss: Optional[float] = None,
        current_turnover: Optional[float] = None
    ) -> List[Dict]:
        """
        Run all stability checks.
        
        Args:
            mean_q: Mean Q-value
            alpha: Current entropy coefficient
            weight_std: Standard deviation of portfolio weights
            actor_loss: Actor loss (optional)
            current_turnover: Current turnover (optional)
            
        Returns:
            List of warning dictionaries
        """
        warnings = []
        
        # Check Q-value explosion
        warn = self._check_q_explosion(mean_q)
        if warn:
            warnings.append(warn)
        
        # Check entropy collapse
        warn = self._check_entropy_collapse(alpha)
        if warn:
            warnings.append(warn)
        
        # Check degenerate actions
        warn = self._check_degenerate_actions(weight_std)
        if warn:
            warnings.append(warn)
        
        # Check loss divergence (if actor loss provided)
        if actor_loss is not None:
            self.recent_losses.append(actor_loss)
            warn = self._check_loss_divergence()
            if warn:
                warnings.append(warn)
        
        # Check churn spike (if turnover provided)
        if current_turnover is not None:
            self.turnover_history.append(current_turnover)
            warn = self._check_churn_spike(current_turnover)
            if warn:
                warnings.append(warn)
        
        # Store warnings
        self.warnings.extend(warnings)
        
        return warnings
    
    def _check_q_explosion(self, mean_q: float) -> Optional[Dict]:
        """Detect Q-value explosion."""
        if abs(mean_q) > self.q_explosion_threshold:
            return {
                'warning': 'Q_VALUE_EXPLOSION',
                'severity': 'HIGH',
                'value': mean_q,
                'threshold': self.q_explosion_threshold,
                'message': f'Mean Q-value = {mean_q:.1f} (threshold: {self.q_explosion_threshold})',
                'recommendation': 'Check reward scaling, reduce learning rate, or adjust gamma'
            }
        return None
    
    def _check_entropy_collapse(self, alpha: float) -> Optional[Dict]:
        """Detect entropy coefficient collapse."""
        if alpha < self.entropy_collapse_threshold:
            return {
                'warning': 'ENTROPY_COLLAPSE',
                'severity': 'MEDIUM',
                'value': alpha,
                'threshold': self.entropy_collapse_threshold,
                'message': f'Entropy coefficient = {alpha:.4f} (threshold: {self.entropy_collapse_threshold})',
                'recommendation': 'Policy may have converged prematurely. Consider increasing target_entropy.'
            }
        return None
    
    def _check_degenerate_actions(self, weight_std: float) -> Optional[Dict]:
        """Detect near-constant portfolio weights."""
        if weight_std < self.degenerate_action_threshold:
            return {
                'warning': 'DEGENERATE_ACTIONS',
                'severity': 'MEDIUM',
                'value': weight_std,
                'threshold': self.degenerate_action_threshold,
                'message': f'Portfolio weight std = {weight_std:.4f} (threshold: {self.degenerate_action_threshold})',
                'recommendation': 'Policy weights are nearly constant. Check reward signal and action space.'
            }
        return None
    
    def _check_loss_divergence(self) -> Optional[Dict]:
        """Detect diverging actor loss."""
        if len(self.recent_losses) < self.loss_window:
            return None
        
        # Fit linear trend
        losses = np.array(self.recent_losses)
        x = np.arange(len(losses))
        trend = np.polyfit(x, losses, deg=1)[0]
        
        # Positive trend = increasing loss (bad)
        if trend > 0.1:
            return {
                'warning': 'LOSS_DIVERGENCE',
                'severity': 'HIGH',
                'value': trend,
                'threshold': 0.1,
                'message': f'Actor loss increasing with trend {trend:.4f}',
                'recommendation': 'Training may be unstable. Check learning rate and hyperparameters.'
            }
        return None
    
    def _check_churn_spike(self, current_turnover: float) -> Optional[Dict]:
        """Detect sudden turnover spikes."""
        if len(self.turnover_history) < 10:
            return None
        
        rolling_mean = np.mean(list(self.turnover_history)[:-1])  # Exclude current
        
        if current_turnover > rolling_mean * self.churn_spike_multiplier:
            return {
                'warning': 'CHURN_SPIKE',
                'severity': 'LOW',
                'value': current_turnover,
                'threshold': rolling_mean * self.churn_spike_multiplier,
                'message': f'Turnover spike: {current_turnover:.3f} (mean: {rolling_mean:.3f})',
                'recommendation': 'May indicate regime change or instability. Monitor for patterns.'
            }
        return None
    
    def get_warning_summary(self) -> Dict:
        """Get summary of all warnings."""
        summary = {
            'total_warnings': len(self.warnings),
            'by_severity': {},
            'by_type': {}
        }
        
        for warn in self.warnings:
            # By severity
            severity = warn['severity']
            summary['by_severity'][severity] = summary['by_severity'].get(severity, 0) + 1
            
            # By type
            wtype = warn['warning']
            summary['by_type'][wtype] = summary['by_type'].get(wtype, 0) + 1
        
        return summary
