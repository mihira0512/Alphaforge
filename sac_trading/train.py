"""Main training script for SAC trading agent."""

import argparse
import pandas as pd
import numpy as np
from pathlib import Path

from sac_trading.env import SACTradingEnv, TradingConfig
from sac_trading.agent import SACTradingAgent, TradingMetricsCallback
from stable_baselines3.common.callbacks import EvalCallback


def prepare_data(filepath: str) -> pd.DataFrame:
    """
    Load and prepare market data.
    
    Expected columns: date, open, high, low, close, volume
    """
    # Load data
    df = pd.read_csv(filepath, parse_dates=['date'])
    df = df.sort_values('date')
    
    # Compute features
    df['returns'] = df['close'].pct_change()
    df['returns_5d'] = df['close'].pct_change(5)
    df['returns_20d'] = df['close'].pct_change(20)
    
    # Normalize price
    df['price_norm'] = (df['close'] - df['close'].mean()) / df['close'].std()
    
    # Momentum
    df['ma_20'] = df['close'].rolling(20).mean()
    df['price_momentum'] = df['close'] / df['ma_20']
    
    # Volatility
    df['vol_20d'] = df['returns'].rolling(20).std()
    df['vol_60d'] = df['returns'].rolling(60).std()
    df['vol_ratio'] = df['vol_20d'] / (df['vol_60d'] + 1e-8)
    
    # Volume
    df['volume_norm'] = (df['volume'] - df['volume'].mean()) / df['volume'].std()
    
    # Drop NaNs
    df = df.fillna(0)
    
    return df


def main():
    parser = argparse.ArgumentParser(description="Train SAC trading agent")
    parser.add_argument("--data", type=str, required=True, help="Path to CSV data file")
    parser.add_argument("--timesteps", type=int, default=100_000, help="Training timesteps")
    parser.add_argument("--output", type=str, default="./models", help="Output directory")
    parser.add_argument("--tensorboard", type=str, default="./logs", help="TensorBoard log dir")
    parser.add_argument("--eval-freq", type=int, default=5000, help="Evaluation frequency")
    
    args = parser.parse_args()
    
    print("="*60)
    print("SAC Trading Agent - Training")
    print("="*60)
    
    # 1. Prepare data
    print("\n1. Loading data...")
    data = prepare_data(args.data)
    print(f"   Loaded {len(data)} records")
    
    # Split train/test
    split_idx = int(len(data) * 0.8)
    train_data = data.iloc[:split_idx]
    test_data = data.iloc[split_idx:]
    
    print(f"   Train: {len(train_data)} | Test: {len(test_data)}")
    
    # 2. Create environments
    print("\n2. Creating environments...")
    config = TradingConfig(
        initial_capital=100_000,
        commission=0.001,
        slippage=0.0005
    )
    
    train_env = SACTradingEnv(train_data, config)
    eval_env = SACTradingEnv(test_data, config)
    
    print(f"   State dim: {train_env.observation_space.shape[0]}")
    print(f"   Action dim: {train_env.action_space.shape[0]}")
    
    # 3. Create agent
    print("\n3. Creating SAC agent...")
    agent = SACTradingAgent(
        train_env,
        learning_rate=3e-4,
        buffer_size=100_000,
        batch_size=256,
        gamma=0.99,
        tau=0.005,
        ent_coef='auto',
        tensorboard_log=args.tensorboard
    )
    
    # 4. Setup callbacks
    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    eval_callback = EvalCallback(
        eval_env,
        best_model_save_path=str(output_dir),
        log_path=str(output_dir),
        eval_freq=args.eval_freq,
        deterministic=True,
        n_eval_episodes=5
    )
    
    metrics_callback = TradingMetricsCallback()
    
    # 5. Train
    print(f"\n4. Training for {args.timesteps:,} timesteps...")
    agent.train(
        total_timesteps=args.timesteps,
        callback=[eval_callback, metrics_callback]
    )
    
    # 6. Save final model
    final_path = output_dir / "sac_trading_final"
    agent.save(str(final_path))
    
    print(f"\n{'='*60}")
    print(f"✅ Training complete!")
    print(f"   Model saved to: {final_path}")
    print(f"   Logs: {args.tensorboard}")
    print(f"{'='*60}")


if __name__ == "__main__":
    main()
