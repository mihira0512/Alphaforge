"""SAC training diagnostics callback."""

from stable_baselines3.common.callbacks import BaseCallback
import numpy as np
import torch
from typing import Optional, Dict
import csv
from pathlib import Path

from sac_trading.diagnostics.monitors import StabilityMonitor


class DiagnosticsCallback(BaseCallback):
    """
    Log SAC diagnostics during training.
    
    Tracks:
    - Custom metrics (Q-values, action entropy, weight std)
    - Stability checks (Q-explosion, entropy collapse, etc.)
    - Warnings (logged automatically)
    
    Integrates with:
    - TensorBoard (real-time)
    - CSV (export)
    - Stability monitor (warnings)
    """
    
    def __init__(
        self,
        log_freq: int = 100,
        enable_checks: bool = True,
        save_csv: bool = True,
        csv_path: Optional[str] = None,
        config: Optional[Dict] = None,
        verbose: int = 0
    ):
        """
        Initialize diagnostics callback.
        
        Args:
            log_freq: Log every N steps
            enable_checks: Run stability checks
            save_csv: Export to CSV
            csv_path: Path to CSV file
            config: Configuration for stability monitor
            verbose: Verbosity level
        """
        super().__init__(verbose)
        self.log_freq = log_freq
        self.enable_checks = enable_checks
        self.save_csv = save_csv
        self.csv_path = csv_path
        
        # Stability monitor
        self.monitor = StabilityMonitor(config or {}) if enable_checks else None
        
        # CSV logging
        self.csv_file = None
        self.csv_writer = None
        
        # Tracking
        self.diagnostics_history = []
    
    def _init_callback(self):
        """Initialize callback (called at start of training)."""
        # Setup CSV
        if self.save_csv and self.csv_path:
            csv_path = Path(self.csv_path)
            csv_path.parent.mkdir(parents=True, exist_ok=True)
            
            self.csv_file = open(csv_path, 'w', newline='')
            self.csv_writer = csv.DictWriter(
                self.csv_file,
                fieldnames=[
                    'step', 'actor_loss', 'critic_loss', 'ent_coef',
                    'mean_q', 'q_std', 'action_entropy', 'weight_std',
                    'warnings'
                ]
            )
            self.csv_writer.writeheader()
    
    def _on_step(self) -> bool:
        """Called at each training step."""
        
        if self.n_calls % self.log_freq != 0:
            return True
        
        # Get SB3 metrics from logger
        actor_loss = self.logger.name_to_value.get('train/actor_loss', 0.0)
        critic_loss = self.logger.name_to_value.get('train/critic_loss', 0.0)
        alpha = self.logger.name_to_value.get('train/ent_coef', 0.2)
        
        # Compute custom metrics
        mean_q = self._compute_mean_q()
        q_std = self._compute_q_std()
        action_entropy = self._compute_action_entropy()
        weight_std = self._compute_weight_std()
        
        # Log to TensorBoard
        self.logger.record("diagnostics/mean_q_value", mean_q)
        self.logger.record("diagnostics/q_std", q_std)
        self.logger.record("diagnostics/action_entropy", action_entropy)
        self.logger.record("diagnostics/weight_std", weight_std)
        
        # Run stability checks
        warnings = []
        if self.enable_checks and self.monitor:
            warnings = self.monitor.check_all(
                mean_q=mean_q,
                alpha=alpha,
                weight_std=weight_std,
                actor_loss=actor_loss,
                current_turnover=None  # Could add if tracking
            )
            
            # Log warnings
            for warn in warnings:
                self.logger.record(f"warnings/{warn['warning']}", 1)
                if self.verbose >= 1:
                    print(f"\n⚠️  {warn['warning']} ({warn['severity']}): {warn['message']}")
                    print(f"   → {warn['recommendation']}")
        
        # Save to CSV
        if self.csv_writer:
            self.csv_writer.writerow({
                'step': self.n_calls,
                'actor_loss': actor_loss,
                'critic_loss': critic_loss,
                'ent_coef': alpha,
                'mean_q': mean_q,
                'q_std': q_std,
                'action_entropy': action_entropy,
                'weight_std': weight_std,
                'warnings': ','.join([w['warning'] for w in warnings]) if warnings else ''
            })
            self.csv_file.flush()
        
        return True
    
    def _on_training_end(self):
        """Called at end of training."""
        if self.csv_file:
            self.csv_file.close()
        
        # Print summary
        if self.monitor and self.verbose >= 1:
            summary = self.monitor.get_warning_summary()
            print("\n" + "="*60)
            print("DIAGNOSTICS SUMMARY")
            print("="*60)
            print(f"Total warnings: {summary['total_warnings']}")
            if summary['by_severity']:
                print("\nBy severity:")
                for severity, count in summary['by_severity'].items():
                    print(f"  {severity}: {count}")
            if summary['by_type']:
                print("\nBy type:")
                for wtype, count in summary['by_type'].items():
                    print(f"  {wtype}: {count}")
            print("="*60)
    
    def _compute_mean_q(self) -> float:
        """Compute mean Q-value from replay buffer."""
        try:
            # Sample from replay buffer
            if self.model.replay_buffer.size() < 256:
                return 0.0
            
            replay_data = self.model.replay_buffer.sample(min(256, self.model.replay_buffer.size()))
            
            # Compute Q-values using SAC critic
            with torch.no_grad():
                # Get Q-values from both critics (SAC uses twin Q)
                q1 = self.model.critic(replay_data.observations, replay_data.actions)
                q2 = self.model.critic_target(replay_data.observations, replay_data.actions)
                
                # Use min (conservative)
                q_values = torch.min(q1, q2)
                mean_q = float(q_values.mean().cpu().numpy())
            
            return mean_q
        except Exception as e:
            if self.verbose >= 2:
                print(f"Warning: Could not compute mean Q: {e}")
            return 0.0
    
    def _compute_q_std(self) -> float:
        """Compute Q-value standard deviation."""
        try:
            if self.model.replay_buffer.size() < 256:
                return 0.0
            
            replay_data = self.model.replay_buffer.sample(min(256, self.model.replay_buffer.size()))
            
            with torch.no_grad():
                q1 = self.model.critic(replay_data.observations, replay_data.actions)
                q_std = float(q1.std().cpu().numpy())
            
            return q_std
        except:
            return 0.0
    
    def _compute_action_entropy(self) -> float:
        """Compute action entropy from policy."""
        try:
            if self.model.replay_buffer.size() < 256:
                return 0.0
            
            replay_data = self.model.replay_buffer.sample(min(256, self.model.replay_buffer.size()))
            
            with torch.no_grad():
                # Get policy distribution
                _, log_prob, _ = self.model.actor.action_log_prob(replay_data.observations)
                entropy = -log_prob.mean().cpu().numpy()
            
            return float(entropy)
        except:
            return 0.0
    
    def _compute_weight_std(self) -> float:
        """Compute standard deviation of portfolio weights."""
        try:
            if self.model.replay_buffer.size() < 256:
                return 0.1
            
            replay_data = self.model.replay_buffer.sample(min(256, self.model.replay_buffer.size()))
            
            # Actions are raw SAC outputs [-1, 1]
            # Need to map through environment's action_to_weights
            # For simplicity, just use action std as proxy
            weight_std = float(replay_data.actions.std().cpu().numpy())
            
            return weight_std
        except:
            return 0.1
