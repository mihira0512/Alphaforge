"""
Training Script for Risk-Aware Agents

Trains PPO agents with risk-aware reward formulations (volatility, drawdown, CVaR).

Usage examples:
    # Volatility penalty
    python experiments/train_risk_aware.py --risk_type volatility --penalty_coef 0.5
    
    # Drawdown penalty
    python experiments/train_risk_aware.py --risk_type drawdown --penalty_coef 0.3
    
    # CVaR penalty
    python experiments/train_risk_aware.py --risk_type cvar --penalty_coef 1.0 --cvar_alpha 0.05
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


def train_risk_aware(
    risk_type="volatility",
    penalty_coef=0.5,
    tickers=None,
    start_date="2015-01-01",
    end_date="2023-12-31",
    total_timesteps=500_000,
    save_path=None,
    seed=42,
    **kwargs
):
    """
    Train risk-aware agent.
    
    Args:
        risk_type: Type of risk penalty ("volatility", "drawdown", "cvar")
        penalty_coef: Risk penalty coefficient
        tickers: List of asset tickers
        start_date: Data start date
        end_date: Data end date
        total_timesteps: Training timesteps
        save_path: Path to save model
        seed: Random seed
        **kwargs: Additional config parameters (e.g., cvar_alpha)
    """
    if tickers is None:
        tickers = ["SPY", "TLT", "GLD"]
    
    if save_path is None:
        save_path = f"./models/{risk_type}_penalty_{penalty_coef}"
    
    print("="*80)
    print(f"TRAINING {risk_type.upper()}-PENALIZED AGENT (λ={penalty_coef})")
    print("="*80)
    
    # Set seed
    set_global_seed(seed)
    
    # Create configuration
    env_config = EnvironmentConfig(
        tickers=tickers,
        start_date=start_date,
        end_date=end_date,
        reward_type=risk_type,
        risk_penalty_coef=penalty_coef,
        episode_length=252,
        seed=seed,
        **{k: v for k, v in kwargs.items() if k in ['cvar_alpha', 'cvar_lookback']}
    )
    
    agent_config = AgentConfig(
        total_timesteps=total_timesteps,
        eval_freq=10_000,
        save_freq=50_000,
        seed=seed
    )
    
    exp_name = f"{risk_type}_penalty_{penalty_coef}"
    exp_config = ExperimentConfig(
        experiment_name=exp_name,
        description=f"PPO agent with {risk_type}-penalized reward (λ={penalty_coef})",
        env_config=env_config,
        agent_config=agent_config,
        random_seed=seed
    )
    
    # Save experiment config
    Path("./experiment_logs").mkdir(parents=True, exist_ok=True)
    exp_config.save(f"./experiment_logs/{exp_name}_config.yaml")
    save_experiment_metadata(
        exp_config.to_dict(),
        "./experiment_logs",
        exp_name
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
        tensorboard_log=f"./logs/{exp_name}"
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
    print_metrics(test_results['metrics'], title=f"Test Set Performance ({risk_type.upper()})")
    
    # Save results
    import json
    results_dict = {
        'risk_type': risk_type,
        'penalty_coef': penalty_coef,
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
    parser = argparse.ArgumentParser(description="Train risk-aware trading agent")
    parser.add_argument("--risk_type", type=str, required=True,
                       choices=["volatility", "drawdown", "cvar"],
                       help="Type of risk penalty")
    parser.add_argument("--penalty_coef", type=float, default=0.5,
                       help="Risk penalty coefficient (λ)")
    parser.add_argument("--tickers", nargs="+", default=["SPY", "TLT", "GLD"],
                       help="List of asset tickers")
    parser.add_argument("--start_date", type=str, default="2015-01-01",
                       help="Data start date (YYYY-MM-DD)")
    parser.add_argument("--end_date", type=str, default="2023-12-31",
                       help="Data end date (YYYY-MM-DD)")
    parser.add_argument("--timesteps", type=int, default=500_000,
                       help="Total training timesteps")
    parser.add_argument("--save_path", type=str, default=None,
                       help="Path to save model (auto-generated if None)")
    parser.add_argument("--seed", type=int, default=42,
                       help="Random seed")
    
    # CVaR-specific parameters
    parser.add_argument("--cvar_alpha", type=float, default=0.05,
                       help="CVaR confidence level (for CVaR penalty)")
    parser.add_argument("--cvar_lookback", type=int, default=20,
                       help="CVaR lookback window (for CVaR penalty)")
    
    args = parser.parse_args()
    
    train_risk_aware(
        risk_type=args.risk_type,
        penalty_coef=args.penalty_coef,
        tickers=args.tickers,
        start_date=args.start_date,
        end_date=args.end_date,
        total_timesteps=args.timesteps,
        save_path=args.save_path,
        seed=args.seed,
        cvar_alpha=args.cvar_alpha,
        cvar_lookback=args.cvar_lookback
    )


if __name__ == "__main__":
    main()
