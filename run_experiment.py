"""
Production Experiment Runner for RL Trading

Design Philosophy:
- Config-driven: All experiments defined in YAML
- Reproducible: Fixed seeds, versioning, artifact tracking
- Observable: Automatic logging to TensorBoard + MLflow
- Modular: Easy to swap algorithms, rewards, assets
- Production-ready: CLI interface, error handling, checkpointing

Usage:
    python run_experiment.py --config configs/baseline.yaml
    python run_experiment.py --config configs/multi_asset.yaml --seed 42
"""

import argparse
import yaml
import json
import hashlib
from pathlib import Path
from typing import Dict, Any, Optional
from dataclasses import dataclass, asdict
from datetime import datetime
import numpy as np
import pandas as pd

# ML tracking (install: pip install mlflow wandb)
try:
    import mlflow
    MLFLOW_AVAILABLE = True
except ImportError:
    MLFLOW_AVAILABLE = False
    print("MLflow not available. Install: pip install mlflow")

try:
    import wandb
    WANDB_AVAILABLE = True
except ImportError:
    WANDB_AVAILABLE = False
    print("Weights & Biases not available. Install: pip install wandb")


# ============================================================================
# Experiment Configuration Schema
# ============================================================================

@dataclass
class ExperimentConfig:
    """Complete experiment configuration."""
    
    # Metadata
    name: str
    description: str
    tags: List[str]
    
    # Reproducibility
    seed: int = 42
    deterministic: bool = True
    
    # Data
    data: Dict[str, Any] = None
    
    # Environment
    environment: Dict[str, Any] = None
    
    # Algorithm
    algorithm: Dict[str, Any] = None
    
    # Reward function
    reward: Dict[str, Any] = None
    
    # Training
    training: Dict[str, Any] = None
    
    # Evaluation
    evaluation: Dict[str, Any] = None
    
    # Logging
    logging: Dict[str, Any] = None
    
    @classmethod
    def from_yaml(cls, config_path: str) -> 'ExperimentConfig':
        """Load config from YAML file."""
        with open(config_path, 'r') as f:
            config_dict = yaml.safe_load(f)
        return cls(**config_dict)
    
    def to_yaml(self, output_path: str):
        """Save config to YAML file."""
        with open(output_path, 'w') as f:
            yaml.dump(asdict(self), f, default_flow_style=False)
    
    def get_experiment_id(self) -> str:
        """Generate unique experiment ID from config hash."""
        config_str = json.dumps(asdict(self), sort_keys=True)
        hash_obj = hashlib.md5(config_str.encode())
        return f"{self.name}_{hash_obj.hexdigest()[:8]}"


# ============================================================================
# Experiment Registry
# ============================================================================

class ExperimentRegistry:
    """Track all experiment runs."""
    
    def __init__(self, base_dir: str = "./experiments"):
        self.base_dir = Path(base_dir)
        self.base_dir.mkdir(exist_ok=True)
        
        self.registry_file = self.base_dir / "registry.json"
        self.experiments = self._load_registry()
    
    def _load_registry(self) -> Dict:
        """Load experiment registry."""
        if self.registry_file.exists():
            with open(self.registry_file, 'r') as f:
                return json.load(f)
        return {}
    
    def _save_registry(self):
        """Save experiment registry."""
        with open(self.registry_file, 'w') as f:
            json.dump(self.experiments, f, indent=2)
    
    def register(
        self,
        experiment_id: str,
        config: ExperimentConfig,
        run_dir: Path
    ):
        """Register new experiment run."""
        self.experiments[experiment_id] = {
            'name': config.name,
            'description': config.description,
            'tags': config.tags,
            'timestamp': datetime.now().isoformat(),
            'seed': config.seed,
            'run_dir': str(run_dir),
            'status': 'running',
        }
        self._save_registry()
    
    def update_status(self, experiment_id: str, status: str, metrics: Dict = None):
        """Update experiment status."""
        if experiment_id in self.experiments:
            self.experiments[experiment_id]['status'] = status
            if metrics:
                self.experiments[experiment_id]['metrics'] = metrics
            self._save_registry()
    
    def get_experiment(self, experiment_id: str) -> Optional[Dict]:
        """Get experiment details."""
        return self.experiments.get(experiment_id)
    
    def list_experiments(self, tag: Optional[str] = None) -> list:
        """List all experiments, optionally filtered by tag."""
        experiments = list(self.experiments.items())
        
        if tag:
            experiments = [
                (id, exp) for id, exp in experiments
                if tag in exp.get('tags', [])
            ]
        
        return experiments


# ============================================================================
# Experiment Runner
# ============================================================================

class ExperimentRunner:
    """
    Production experiment runner.
    
    Features:
    - Config-driven experiments
    - Automatic logging (TensorBoard, MLflow, W&B)
    - Reproducible runs (seeding, versioning)
    - Checkpointing and resume
    - Metric tracking and comparison
    """
    
    def __init__(
        self,
        config: ExperimentConfig,
        output_dir: Optional[str] = None
    ):
        self.config = config
        
        # Setup directories
        if output_dir:
            self.output_dir = Path(output_dir)
        else:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            self.output_dir = Path(f"./runs/{config.name}_{timestamp}")
        
        self.output_dir.mkdir(parents=True, exist_ok=True)
        
        # Subdirectories
        self.checkpoints_dir = self.output_dir / "checkpoints"
        self.logs_dir = self.output_dir / "logs"
        self.metrics_dir = self.output_dir / "metrics"
        self.config_dir = self.output_dir / "config"
        
        for dir in [self.checkpoints_dir, self.logs_dir, self.metrics_dir, self.config_dir]:
            dir.mkdir(exist_ok=True)
        
        # Save config
        self.config.to_yaml(str(self.config_dir / "experiment_config.yaml"))
        
        # Setup logging
        self._setup_logging()
        
        # Setup reproducibility
        self._setup_reproducibility()
        
        # Registry
        self.registry = ExperimentRegistry()
        self.experiment_id = config.get_experiment_id()
        
        print(f"Experiment Runner Initialized:")
        print(f"  Name: {config.name}")
        print(f"  ID: {self.experiment_id}")
        print(f"  Output: {self.output_dir}")
    
    def _setup_logging(self):
        """Setup logging backends."""
        logging_config = self.config.logging or {}
        
        # TensorBoard (default)
        self.use_tensorboard = logging_config.get('tensorboard', True)
        if self.use_tensorboard:
            self.tensorboard_dir = self.logs_dir / "tensorboard"
            self.tensorboard_dir.mkdir(exist_ok=True)
        
        # MLflow
        self.use_mlflow = logging_config.get('mlflow', False) and MLFLOW_AVAILABLE
        if self.use_mlflow:
            mlflow.set_tracking_uri(logging_config.get('mlflow_uri', './mlruns'))
            mlflow.set_experiment(self.config.name)
        
        # Weights & Biases
        self.use_wandb = logging_config.get('wandb', False) and WANDB_AVAILABLE
        if self.use_wandb:
            wandb.init(
                project=logging_config.get('wandb_project', 'rl-trading'),
                name=self.config.name,
                config=asdict(self.config),
                dir=str(self.logs_dir)
            )
    
    def _setup_reproducibility(self):
        """Setup reproducibility (seeding, determinism)."""
        seed = self.config.seed
        
        # Numpy
        np.random.seed(seed)
        
        # Python random
        import random
        random.seed(seed)
        
        # PyTorch (if available)
        try:
            import torch
            torch.manual_seed(seed)
            if torch.cuda.is_available():
                torch.cuda.manual_seed_all(seed)
            
            if self.config.deterministic:
                torch.backends.cudnn.deterministic = True
                torch.backends.cudnn.benchmark = False
        except ImportError:
            pass
        
        print(f"Reproducibility: Seed={seed}, Deterministic={self.config.deterministic}")
    
    def run(self):
        """Run complete experiment."""
        try:
            # Register experiment
            self.registry.register(self.experiment_id, self.config, self.output_dir)
            
            if self.use_mlflow:
                with mlflow.start_run():
                    self._execute_experiment()
            else:
                self._execute_experiment()
            
            # Update status
            self.registry.update_status(
                self.experiment_id,
                'completed',
                self._get_final_metrics()
            )
            
            print(f"\n{'='*60}")
            print(f"Experiment Completed: {self.experiment_id}")
            print(f"{'='*60}")
            
        except Exception as e:
            print(f"\n{'='*60}")
            print(f"Experiment Failed: {str(e)}")
            print(f"{'='*60}")
            
            self.registry.update_status(self.experiment_id, 'failed')
            raise
        
        finally:
            if self.use_wandb:
                wandb.finish()
    
    def _execute_experiment(self):
        """Execute experiment steps."""
        # 1. Load data
        print("\n1. Loading data...")
        data = self._load_data()
        
        # 2. Create environment
        print("\n2. Creating environment...")
        env = self._create_environment(data)
        
        # 3. Create agent
        print("\n3. Creating agent...")
        agent = self._create_agent(env)
        
        # 4. Train
        print("\n4. Training...")
        self._train(agent, env)
        
        # 5. Evaluate
        print("\n5. Evaluating...")
        metrics = self._evaluate(agent, env)
        
        # 6. Save results
        print("\n6. Saving results...")
        self._save_results(agent, metrics)
    
    def _load_data(self) -> pd.DataFrame:
        """Load and preprocess data."""
        data_config = self.config.data
        
        # This is a simplified version - in production, use actual data loaders
        # from data.acquisition import download_data
        # data = download_data(**data_config)
        
        print(f"  Data config: {data_config}")
        
        # For demo, return empty dataframe
        return pd.DataFrame()
    
    def _create_environment(self, data):
        """Create trading environment."""
        env_config = self.config.environment
        reward_config = self.config.reward
        
        print(f"  Environment: {env_config.get('type')}")
        print(f"  Reward: {reward_config.get('type')}")
        
        # This is where you'd create actual environment
        # from rltrading_env import VectorizedTradingEnv
        # env = VectorizedTradingEnv(data, env_config)
        
        return None  # Placeholder
    
    def _create_agent(self, env):
        """Create RL agent."""
        algo_config = self.config.algorithm
        
        print(f"  Algorithm: {algo_config.get('type')}")
        print(f"  Hyperparameters: {algo_config.get('params')}")
        
        # This is where you'd create actual agent
        # from stable_baselines3 import PPO
        # agent = PPO(env=env, **algo_config['params'])
        
        return None  # Placeholder
    
    def _train(self, agent, env):
        """Train agent."""
        training_config = self.config.training
        
        timesteps = training_config.get('total_timesteps', 100000)
        
        print(f"  Total timesteps: {timesteps}")
        
        # This is where you'd train
        # agent.learn(total_timesteps=timesteps, callback=self._get_callbacks())
        
        # Simulate training for demo
        for step in range(0, timesteps, 10000):
            self._log_metrics({
                'step': step,
                'reward': np.random.randn() * 0.1,
                'episode_length': 100 + np.random.randint(-10, 10),
            })
    
    def _evaluate(self, agent, env) -> Dict:
        """Evaluate agent."""
        eval_config = self.config.evaluation
        
        n_episodes = eval_config.get('n_episodes', 10)
        
        print(f"  Evaluation episodes: {n_episodes}")
        
        # Simulate evaluation
        metrics = {
            'mean_reward': np.random.randn(),
            'sharpe_ratio': np.random.rand() * 2,
            'max_drawdown': -np.random.rand() * 0.2,
            'total_return': np.random.rand() * 0.3,
        }
        
        return metrics
    
    def _save_results(self, agent, metrics: Dict):
        """Save experiment results."""
        # Save metrics
        metrics_file = self.metrics_dir / "final_metrics.json"
        with open(metrics_file, 'w') as f:
            json.dump(metrics, f, indent=2)
        
        # Save model (if agent exists)
        # agent.save(str(self.checkpoints_dir / "final_model"))
        
        print(f"  Results saved to: {self.output_dir}")
    
    def _get_callbacks(self):
        """Get training callbacks."""
        # This is where you'd create callbacks
        # from stable_baselines3.common.callbacks import EvalCallback, CheckpointCallback
        # callbacks = [...]
        return []
    
    def _log_metrics(self, metrics: Dict):
        """Log metrics to all backends."""
        # TensorBoard
        if self.use_tensorboard:
            # Write to TensorBoard
            pass
        
        # MLflow
        if self.use_mlflow:
            for key, value in metrics.items():
                if isinstance(value, (int, float)):
                    mlflow.log_metric(key, value, step=metrics.get('step', 0))
        
        # Weights & Biases
        if self.use_wandb:
            wandb.log(metrics)
    
    def _get_final_metrics(self) -> Dict:
        """Get final experiment metrics."""
        metrics_file = self.metrics_dir / "final_metrics.json"
        if metrics_file.exists():
            with open(metrics_file, 'r') as f:
                return json.load(f)
        return {}


# ============================================================================
# CLI Interface
# ============================================================================

def main():
    """Main CLI entry point."""
    parser = argparse.ArgumentParser(
        description="Run RL trading experiments",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Run baseline experiment
  python run_experiment.py --config configs/baseline.yaml
  
  # Run with custom seed
  python run_experiment.py --config configs/baseline.yaml --seed 123
  
  # Resume from checkpoint
  python run_experiment.py --config configs/baseline.yaml --resume ./runs/exp_001
  
  # List all experiments
  python run_experiment.py --list
  
  # Compare experiments
  python run_experiment.py --compare exp_001 exp_002
        """
    )
    
    parser.add_argument(
        '--config',
        type=str,
        help='Path to experiment config YAML'
    )
    
    parser.add_argument(
        '--seed',
        type=int,
        help='Random seed (overrides config)'
    )
    
    parser.add_argument(
        '--output-dir',
        type=str,
        help='Output directory for results'
    )
    
    parser.add_argument(
        '--resume',
        type=str,
        help='Resume from checkpoint directory'
    )
    
    parser.add_argument(
        '--list',
        action='store_true',
        help='List all experiments'
    )
    
    parser.add_argument(
        '--compare',
        nargs='+',
        help='Compare multiple experiments'
    )
    
    parser.add_argument(
        '--tag',
        type=str,
        help='Filter experiments by tag'
    )
    
    args = parser.parse_args()
    
    # List experiments
    if args.list:
        registry = ExperimentRegistry()
        experiments = registry.list_experiments(tag=args.tag)
        
        print("\nExperiments:")
        print("-" * 80)
        for exp_id, exp_data in experiments:
            print(f"ID: {exp_id}")
            print(f"  Name: {exp_data['name']}")
            print(f"  Status: {exp_data['status']}")
            print(f"  Timestamp: {exp_data['timestamp']}")
            print(f"  Tags: {', '.join(exp_data.get('tags', []))}")
            print()
        
        return
    
    # Compare experiments
    if args.compare:
        compare_experiments(args.compare)
        return
    
    # Run experiment
    if not args.config:
        parser.error("--config is required for running experiments")
    
    # Load config
    config = ExperimentConfig.from_yaml(args.config)
    
    # Override seed if specified
    if args.seed is not None:
        config.seed = args.seed
    
    # Create runner
    runner = ExperimentRunner(config, output_dir=args.output_dir)
    
    # Run
    runner.run()


def compare_experiments(experiment_ids: list):
    """Compare multiple experiments."""
    registry = ExperimentRegistry()
    
    print("\nExperiment Comparison:")
    print("=" * 80)
    
    # Collect metrics
    all_metrics = []
    for exp_id in experiment_ids:
        exp = registry.get_experiment(exp_id)
        if exp:
            metrics = exp.get('metrics', {})
            metrics['id'] = exp_id
            metrics['name'] = exp['name']
            all_metrics.append(metrics)
    
    # Display comparison table
    if all_metrics:
        df = pd.DataFrame(all_metrics)
        print(df.to_string(index=False))
    else:
        print("No experiments found with those IDs")


# ============================================================================
# Example Usage
# ============================================================================

if __name__ == "__main__":
    main()
