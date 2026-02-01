"""Main training script - CLI interface."""

import argparse
from pathlib import Path
import yaml
from rltrading.env import TradingEnv, TradingEnvConfig, ProductionRewardFunction, RewardConfig
from rltrading.agents import PPOAgent
from rltrading.training import Trainer
from rltrading.data import load_market_data, split_data


def main():
    parser = argparse.ArgumentParser(description="Train RL trading agent")
    parser.add_argument("--config", type=str, required=True, help="Config YAML file")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument("--output-dir", type=str, default="./runs", help="Output directory")
    
    args = parser.parse_args()
    
    # Load config
    with open(args.config, 'r') as f:
        config = yaml.safe_load(f)
    
    print(f"{'='*60}")
    print(f"Training: {config.get('experiment', {}).get('name', 'experiment')}")
    print(f"{'='*60}\n")
    
    # 1. Load data
    print("1. Loading data...")
    data_cfg = config.get('data', {})
    data = load_market_data(
        symbols=data_cfg.get('symbols', ['SPY']),
        start_date=data_cfg.get('start_date', '2020-01-01'),
        end_date=data_cfg.get('end_date', '2023-12-31')
    )
    
    train_data, val_data, test_data = split_data(data)
    print(f"   Train: {len(train_data)} samples")
    print(f"   Val: {len(val_data)} samples")
    print(f"   Test: {len(test_data)} samples")
    
    # 2. Create environments
    print("\n2. Creating environments...")
    env_cfg = config.get('env', {})
    reward_cfg = config.get('reward', {})
    
    reward_fn = ProductionRewardFunction(RewardConfig(**reward_cfg.get('config', {})))
    
    train_env = TradingEnv(
        train_data,
        TradingEnvConfig(**env_cfg),
        mode="train",
        reward_function=reward_fn
    )
    val_env = TradingEnv(val_data, TradingEnvConfig(**env_cfg), mode="val", reward_function=reward_fn)
    
    # 3. Create agent
    print("\n3. Creating agent...")
    agent_cfg = config.get('agent', {})
    agent = PPOAgent(train_env, **agent_cfg.get('params', {}))
    
    # 4. Train
    print("\n4. Training...")
    training_cfg = config.get('training', {})
    trainer = Trainer(agent, train_env, val_env)
    
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    trainer.train(
        total_timesteps=training_cfg.get('total_timesteps', 100000),
        save_freq=training_cfg.get('save_freq', 10000),
        eval_freq=training_cfg.get('eval_freq', 5000),
        save_dir=str(output_dir / "checkpoints")
    )
    
    # 5. Evaluate
    print("\n5. Final evaluation...")
    results = trainer.evaluate(n_episodes=10)
    print(f"\nResults:")
    print(f"  Mean Reward: {results['mean_reward']:.4f}")
    print(f"  Std Reward:  {results['std_reward']:.4f}")
    
    # Save final model
    final_path = output_dir / "final_model"
    trainer.save_checkpoint(str(final_path))
    print(f"\n✅ Training complete! Model saved to {final_path}")


if __name__ == "__main__":
    main()
