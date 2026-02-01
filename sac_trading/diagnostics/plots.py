"""Diagnostic visualization for SAC training."""

import matplotlib.pyplot as plt
import numpy as np
from typing import Optional, List
import seaborn as sns


class DiagnosticPlotter:
    """Generate training diagnostic plots."""
    
    def __init__(self):
        """Initialize plotter."""
        try:
            plt.style.use('seaborn-v0_8-darkgrid')
        except:
            pass
    
    def plot_losses(
        self,
        actor_losses: np.ndarray,
        critic_losses: np.ndarray,
        save_path: str
    ):
        """
        Plot actor and critic losses.
        
        Args:
            actor_losses: Array of actor losses
            critic_losses: Array of critic losses
            save_path: Where to save plot
        """
        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 8))
        
        steps = np.arange(len(actor_losses))
        
        # Actor loss
        ax1.plot(steps, actor_losses, linewidth=1.5, color='#2E86AB', alpha=0.7, label='Actor Loss')
        ax1.set_ylabel('Actor Loss', fontsize=11)
        ax1.set_title('Policy Learning Curve', fontsize=13, fontweight='bold')
        ax1.grid(True, alpha=0.3)
        ax1.legend()
        
        # Critic loss
        ax2.plot(steps, critic_losses, linewidth=1.5, color='#A23B72', alpha=0.7, label='Critic Loss')
        ax2.set_xlabel('Training Steps', fontsize=11)
        ax2.set_ylabel('Critic Loss', fontsize=11)
        ax2.set_title('Critic Learning Curve', fontsize=13, fontweight='bold')
        ax2.grid(True, alpha=0.3)
        ax2.legend()
        
        plt.tight_layout()
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.close()
    
    def plot_alpha_evolution(
        self,
        alpha_values: np.ndarray,
        save_path: str,
        target_entropy: Optional[float] = None
    ):
        """
        Plot entropy coefficient (alpha) over time.
        
        Args:
            alpha_values: Array of alpha values
            save_path: Where to save plot
            target_entropy: Target entropy line (optional)
        """
        plt.figure(figsize=(12, 5))
        
        steps = np.arange(len(alpha_values))
        
        plt.plot(steps, alpha_values, linewidth=2, color='#F18F01', label='Alpha (ent_coef)')
        
        # Add reference lines
        plt.axhline(0.01, color='red', linestyle='--', alpha=0.5, label='Collapse Threshold')
        plt.axhline(0.2, color='green', linestyle='--', alpha=0.5, label='Typical Range')
        plt.axhline(0.5, color='green', linestyle='--', alpha=0.5)
        
        plt.xlabel('Training Steps', fontsize=12)
        plt.ylabel('Entropy Coefficient (α)', fontsize=12)
        plt.title('Exploration Tuning', fontsize=14, fontweight='bold')
        plt.legend(fontsize=10)
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.close()
    
    def plot_action_entropy(
        self,
        entropy_values: np.ndarray,
        save_path: str,
        target_entropy: Optional[float] = None
    ):
        """
        Plot action entropy over time.
        
        Args:
            entropy_values: Array of entropy values
            save_path: Where to save plot
            target_entropy: Target entropy (optional)
        """
        plt.figure(figsize=(12, 5))
        
        steps = np.arange(len(entropy_values))
        
        plt.plot(steps, entropy_values, linewidth=1.5, color='#6A4C93', alpha=0.7, label='Action Entropy')
        
        # Target line
        if target_entropy is not None:
            plt.axhline(target_entropy, color='red', linestyle='--', linewidth=2, 
                       label=f'Target: {target_entropy:.2f}')
        
        plt.xlabel('Training Steps', fontsize=12)
        plt.ylabel('Entropy', fontsize=12)
        plt.title('Policy Diversity', fontsize=14, fontweight='bold')
        plt.legend(fontsize=10)
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.close()
    
    def plot_q_values(
        self,
        q_mean: np.ndarray,
        q_std: Optional[np.ndarray] = None,
        save_path: str = None
    ):
        """
        Plot Q-value statistics.
        
        Args:
            q_mean: Mean Q-values over time
            q_std: Std of Q-values (optional)
            save_path: Where to save plot
        """
        plt.figure(figsize=(12, 5))
        
        steps = np.arange(len(q_mean))
        
        plt.plot(steps, q_mean, linewidth=2, color='#06A77D', label='Mean Q-Value')
        
        # Add confidence band if std provided
        if q_std is not None:
            plt.fill_between(
                steps,
                q_mean - q_std,
                q_mean + q_std,
                alpha=0.2,
                color='#06A77D',
                label='± 1 Std'
            )
        
        # Warning lines
        plt.axhline(1000, color='red', linestyle='--', alpha=0.5, label='Explosion Threshold')
        plt.axhline(-1000, color='red', linestyle='--', alpha=0.5)
        
        plt.xlabel('Training Steps', fontsize=12)
        plt.ylabel('Q-Value', fontsize=12)
        plt.title('Value Function Estimates', fontsize=14, fontweight='bold')
        plt.legend(fontsize=10)
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.close()
    
    def plot_all_diagnostics(
        self,
        diagnostics: dict,
        save_dir: str
    ):
        """
        Generate all diagnostic plots.
        
        Args:
            diagnostics: Dict with all diagnostic arrays
            save_dir: Directory to save plots
        """
        import os
        os.makedirs(save_dir, exist_ok=True)
        
        # Losses
        if 'actor_loss' in diagnostics and 'critic_loss' in diagnostics:
            self.plot_losses(
                diagnostics['actor_loss'],
                diagnostics['critic_loss'],
                os.path.join(save_dir, 'losses.png')
            )
        
        # Alpha
        if 'alpha' in diagnostics:
            self.plot_alpha_evolution(
                diagnostics['alpha'],
                os.path.join(save_dir, 'alpha.png')
            )
        
        # Action entropy
        if 'action_entropy' in diagnostics:
            self.plot_action_entropy(
                diagnostics['action_entropy'],
                os.path.join(save_dir, 'entropy.png'),
                target_entropy=diagnostics.get('target_entropy')
            )
        
        # Q-values
        if 'q_mean' in diagnostics:
            self.plot_q_values(
                diagnostics['q_mean'],
                diagnostics.get('q_std'),
                os.path.join(save_dir, 'q_values.png')
            )
