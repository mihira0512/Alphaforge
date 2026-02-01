"""Evaluator for trained SAC trading agents."""

import json
import numpy as np
from pathlib import Path
from typing import Dict, List, Optional

from sac_trading.agent import SACTradingAgent
from sac_trading.env import MultiAssetSACEnv, PortfolioConfig
from sac_trading.evaluation.metrics import PortfolioMetrics
from sac_trading.evaluation.plots import Portfolio Plotter

from stable_baselines3.common.vec_env import VecNormalize


class Evaluator:
    """
    Evaluate trained SAC trading agents.
    
    Runs deterministic evaluation without exploration and generates
    comprehensive performance reports.
    """
    
    def __init__(
        self,
        model_path: str,
        output_dir: str,
        vec_normalize_path: Optional[str] = None
    ):
        """
        Initialize evaluator.
        
        Args:
            model_path: Path to trained model (.zip)
            output_dir: Directory for evaluation outputs
            vec_normalize_path: Path to VecNormalize stats (.pkl)
        """
        self.model_path = Path(model_path)
        self.output_dir = Path(output_dir)
        self.vec_normalize_path = Path(vec_normalize_path) if vec_normalize_path else None
        
        # Create output directory
        self.output_dir.mkdir(parents=True, exist_ok=True)
        
        self.agent = None
    
    def load_model(self, env):
        """Load trained model."""
        print(f"  Loading model from {self.model_path}...")
        self.agent = SACTradingAgent.load(str(self.model_path), env)
        return self.agent
    
    def load_vec_normalize(self, env):
        """Load VecNormalize stats if available."""
        if self.vec_normalize_path and self.vec_normalize_path.exists():
            print(f"  Loading VecNormalize from {self.vec_normalize_path}...")
            env = VecNormalize.load(str(self.vec_normalize_path), env)
            env.training = False  # Disable updates
            env.norm_reward = False  # Don't normalize rewards in eval
        return env
    
    def run_episode(
        self,
        env,
        deterministic: bool = True
    ) -> Dict:
        """
        Run single evaluation episode.
        
        Args:
            env: Environment
            deterministic: Use deterministic policy (no exploration)
            
        Returns:
            Dictionary with trajectory data
        """
        obs, _ = env.reset()
        
        portfolio_values = []
        weights_history = []
        actions_history = []
        rewards_history = []
        
        done = False
        step = 0
        
        while not done:
            # Get action (deterministic = no exploration)
            action, _ = self.agent.predict(obs, deterministic=deterministic)
            
            # Step environment
            obs, reward, done, _, info = env.step(action)
            
            # Extract info
            if isinstance(env, VecNormalize):
                # VecNormalize wraps environment, get from first env
                actual_info = info[0] if isinstance(info, list) else info
            else:
                actual_info = info
            
            # Record trajectory
            portfolio_values.append(actual_info.get('portfolio_value', 0))
            weights_history.append(actual_info.get('weights', np.zeros(1)))
            actions_history.append(action)
            rewards_history.append(reward)
            
            step += 1
        
        return {
            'portfolio_values': np.array(portfolio_values),
            'weights': np.array(weights_history),
            'actions': np.array(actions_history),
            'rewards': np.array(rewards_history),
        }
    
    def evaluate(
        self,
        env,
        n_episodes: int = 1,
        asset_names: Optional[List[str]] = None
    ) -> Dict:
        """
        Run full evaluation.
        
        Args:
            env: Environment to evaluate on
            n_episodes: Number of episodes to run
            asset_names: Names of assets for plots
            
        Returns:
            Evaluation metrics
        """
        print(f"\nEvaluating model on {n_episodes} episode(s)...")
        
        # Load model
        self.load_model(env)
        
        # Load VecNormalize if used
        env = self.load_vec_normalize(env)
        
        # Run episodes
        episode_results = []
        for i in range(n_episodes):
            print(f"  Running episode {i+1}/{n_episodes}...")
            result = self.run_episode(env, deterministic=True)
            episode_results.append(result)
            print(f"    Final value: ${result['portfolio_values'][-1]:,.2f}")
        
        # Aggregate results (use first episode for simplicity)
        # In production, could average metrics across episodes
        aggregated = episode_results[0]
        
        # Compute metrics
        print("\nComputing metrics...")
        metrics = PortfolioMetrics.compute_all(aggregated)
        
        # Generate plots
        print("Generating plots...")
        self._generate_plots(aggregated, asset_names)
        
        # Save results
        print("Saving results...")
        self._save_results(metrics, aggregated)
        
        print(f"\n✅ Evaluation complete! Results saved to: {self.output_dir}")
        
        return metrics
    
    def _generate_plots(
        self,
        results: Dict,
        asset_names: Optional[List[str]] = None
    ):
        """Generate all visualizations."""
        plots_dir = self.output_dir / "plots"
        plots_dir.mkdir(exist_ok=True)
        
        plotter = PortfolioPlotter()
        
        # Equity curve
        plotter.plot_equity_curve(
            results['portfolio_values'],
            save_path=str(plots_dir / "equity_curve.png")
        )
        
        # Drawdown
        plotter.plot_drawdown(
            results['portfolio_values'],
            save_path=str(plots_dir / "drawdown.png")
        )
        
        # Weight heatmap
        plotter.plot_weight_heatmap(
            results['weights'],
            asset_names=asset_names,
            save_path=str(plots_dir / "weight_heatmap.png")
        )
        
        # Turnover
        plotter.plot_turnover(
            results['weights'],
            save_path=str(plots_dir / "turnover.png")
        )
        
        # Rolling metrics
        plotter.plot_rolling_metrics(
            results['portfolio_values'],
            save_path=str(plots_dir / "rolling_metrics.png")
        )
    
    def _save_results(self, metrics: Dict, results: Dict):
        """Save metrics and summary report."""
        # Save metrics JSON
        metrics_path = self.output_dir / "metrics.json"
        with open(metrics_path, 'w') as f:
            json.dump(metrics, f, indent=2)
        
        # Generate summary markdown
        self._generate_summary(metrics)
    
    def _generate_summary(self, metrics: Dict):
        """Generate markdown summary report."""
        summary = f"""# Evaluation Report

**Model**: {self.model_path.name}  
**Date**: {metrics['evaluation_date']}  
**Episode Length**: {metrics['episode_length']} steps

---

## 📊 Performance Summary

### Returns
- **Cumulative Return**: {metrics['returns']['cumulative_return']*100:.2f}%
- **Annualized Return**: {metrics['returns']['annualized_return']*100:.2f}%
- **Mean Daily Return**: {metrics['returns']['mean_daily_return']*100:.4f}%

### Risk-Adjusted Returns
- **Sharpe Ratio**: {metrics['risk_adjusted']['sharpe_ratio']:.3f}
- **Sortino Ratio**: {metrics['risk_adjusted']['sortino_ratio']:.3f}
- **Calmar Ratio**: {metrics['risk_adjusted']['calmar_ratio']:.3f}

---

## 📉 Risk Metrics

- **Annualized Volatility**: {metrics['risk']['annualized_volatility']*100:.2f}%
- **Max Drawdown**: {metrics['risk']['max_drawdown']*100:.2f}%
- **Max Drawdown Duration**: {metrics['risk']['max_drawdown_duration']} steps
- **Downside Volatility**: {metrics['risk']['downside_volatility']*100:.2f}%

---

## 💼 Trading Activity

- **Average Turnover**: {metrics['trading']['average_turnover']:.4f}
- **Concentration (HHI)**: {metrics['trading']['average_concentration_hhi']:.3f}
- **Active Positions**: {metrics['trading']['average_active_positions']:.1f}

---

## 📈 Visualizations

See `plots/` directory for:
- Equity curve
- Drawdown timeline
- Portfolio weight heatmap
- Turnover over time
- Rolling Sharpe & volatility

---

**Initial Value**: ${metrics['initial_value']:,.2f}  
**Final Value**: ${metrics['final_value']:,.2f}
"""
        
        summary_path = self.output_dir / "summary.md"
        with open(summary_path, 'w') as f:
            f.write(summary)
