"""
Training Script for Baseline Agent

Trains a PPO agent with baseline (return-only) reward.
This serves as the reference point for comparison with risk-aware agents.

Usage:
    python experiments/train_baseline.py --timesteps 500000 --save_path ./models/baseline
"""

import argparse
from pathlib import Path
import warnings
warnings.filterwarnings('ignore')

from config.env_config import EnvironmentConfig
from config.agent_config import AgentConfig
from config.experiment_config import ExperimentConfig
from data.acquisition import prepare_dataset
from data.preprocessing import create_preprocessor
from environments.trading_env import TradingEnvironment
from agents.ppo_agent import PPOTradingAgent
from evaluation.metrics import compute_all_metrics, print_metrics
from utils.reproducibility import set_global_seed, save_experiment_metadata


def train_baseline(
    tickers=None,
    start_date="2015-01-01",
    end_date="2023-12-31",
    total_timesteps=500_000,
    save_path="./models/baseline",
    seed=42
):
    """
    Train baseline agent.
    
    Args:
        tickers: List of asset tickers (default: SPY, TLT, GLD)
        start_date: Data start date
        end_date: Data end date
        total_timesteps: Training timesteps
        save_path: Path to save model
        seed: Random seed
    """
    if tickers is None:
        tickers = ["SPY", "TLT", "GLD"]
    
    print("="*80)
    print("TRAINING BASELINE AGENT")
    print("="*80)
    
    # Set seed
    set_global_seed(seed)
    
    # Create configuration
    env_config = EnvironmentConfig(
        tickers=tickers,
        start_date=start_date,
        end_date=end_date,
        reward_type="baseline",
        episode_length=252,  # 1 year episodes
        seed=seed
    )
    
    agent_config = AgentConfig(
        total_timesteps=total_timesteps,
        eval_freq=10_000,
        save_freq=50_000,
        seed=seed
    )
    
    exp_config = ExperimentConfig(
        experiment_name="baseline_training",
        description="Baseline PPO agent with return-only reward",
        env_config=env_config,
        agent_config=agent_config,
        random_seed=seed
    )
    
    # Save experiment config
    Path("./experiment_logs").mkdir(parents=True, exist_ok=True)
    exp_config.save("./experiment_logs/baseline_config.yaml")
    save_experiment_metadata(
        exp_config.to_dict(),
        "./experiment_logs",
        "baseline_training"
    )
    
    # Download and prepare data
    print("\n" + "="*80)
    print("DATA PREPARATION")
    print("="*80)
    
    train_data, val_data, test_data = prepare_dataset(
        tickers=tickers,
        start_date=start_date,
        end_date=end_date,
        save_dir="./data/raw"
    )
    
    # Preprocess
    preprocessor = create_preprocessor(
        train_data,
        lookback_window=env_config.lookback_window,
        use_technical_indicators=env_config.use_technical_indicators
    )
    
    train_processed = preprocessor.preprocess(train_data)
    val_processed = preprocessor.preprocess(val_data)
    test_processed = preprocessor.preprocess(test_data)
    
    print(f"✓ Data preprocessed: {len(train_processed)} train samples")
    
    # Create environments
    print("\n" + "="*80)
    print("ENVIRONMENT SETUP")
    print("="*80)
    
    train_env = TradingEnvironment(train_processed, env_config, mode="train")
    val_env = TradingEnvironment(val_processed, env_config, mode="val")
    test_env = TradingEnvironment(test_processed, env_config, mode="test")
    
    # Create agent
    print("\n" + "="*80)
    print("AGENT SETUP")
    print("="*80)
    
    agent = PPOTradingAgent(
        env=train_env,
        config=agent_config,
        tensorboard_log="./logs/baseline"
    )
    
    # Train
    print("\n" + "="*80)
    print("TRAINING")
    print("="*80)
    
    agent.train(
        total_timesteps=total_timesteps,
        eval_env=val_env,
        checkpoint_dir=f"{save_path}/checkpoints"
    )
    
    # Save final model
    agent.save(f"{save_path}/final_model")
    
    # Evaluate on test set
    print("\n" + "="*80)
    print("FINAL EVALUATION")
    print("="*80)
    
    test_results = agent.evaluate(test_env, n_episodes=10, deterministic=True)
    print_metrics(test_results['metrics'], title="Test Set Performance")
    
    # Save results
    import json
    results_dict = {
        'test_metrics': test_results['metrics'],
        'mean_episode_return': test_results['mean_episode_return'],
        'config': exp_config.to_dict()
    }
    
    Path(f"{save_path}/results").mkdir(parents=True, exist_ok=True)
    with open(f"{save_path}/results/test_results.json", 'w') as f:
        json.dump(results_dict, f, indent=2, default=str)
    
    print(f"\n✓ Training complete! Model saved to {save_path}")
    print(f"✓ Results saved to {save_path}/results/test_results.json")
    
    return agent, test_results


def main():
    parser = argparse.ArgumentParser(description="Train baseline trading agent")
    parser.add_argument("--tickers", nargs="+", default=["SPY", "TLT", "GLD"],
                       help="List of asset tickers")
    parser.add_argument("--start_date", type=str, default="2015-01-01",
                       help="Data start date (YYYY-MM-DD)")
    parser.add_argument("--end_date", type=str, default="2023-12-31",
                       help="Data end date (YYYY-MM-DD)")
    parser.add_argument("--timesteps", type=int, default=500_000,
                       help="Total training timesteps")
    parser.add_argument("--save_path", type=str, default="./models/baseline",
                       help="Path to save model")
    parser.add_argument("--seed", type=int, default=42,
                       help="Random seed")
    
    args = parser.parse_args()
    
    train_baseline(
        tickers=args.tickers,
        start_date=args.start_date,
        end_date=args.end_date,
        total_timesteps=args.timesteps,
        save_path=args.save_path,
        seed=args.seed
    )


if __name__ == "__main__":
    main()
