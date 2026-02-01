"""Training script for multi-asset portfolio SAC agent."""

import argparse
import pandas as pd
import numpy as np
import yaml
from pathlib import Path

from sac_trading.env.multi_asset_env import MultiAssetSACEnv, PortfolioConfig
from sac_trading.agent import SACTradingAgent, TradingMetricsCallback
from stable_baselines3.common.callbacks import EvalCallback


def prepare_multi_asset_data(symbols, start_date, end_date):
    """
    Prepare multi-asset data.
    
    Returns: MultiIndex DataFrame (date, asset_id)
    """
    import yfinance as yf
    
    data_frames = []
    
    for i, symbol in enumerate(symbols):
        print(f"  Loading {symbol}...")
        df = yf.download(symbol, start=start_date, end=end_date, progress=False)
        
        if df.empty:
            print(f"    Warning: No data for {symbol}")
            continue
        
        # Compute features
        df['returns'] = df['Close'].pct_change()
        df['returns_5d'] = df['Close'].pct_change(5)
        df['returns_20d'] = df['Close'].pct_change(20)
        
        df['vol_20d'] = df['returns'].rolling(20).std()
        df['vol_60d'] = df['returns'].rolling(60).std()
        df['vol_ratio'] = df['vol_20d'] / (df['vol_60d'] + 1e-8)
        
        df['ma_20'] = df['Close'].rolling(20).mean()
        df['price_momentum'] = df['Close'] / (df['ma_20'] + 1e-8)
        
        df['volume_norm'] = (df['Volume'] - df['Volume'].mean()) / (df['Volume'].std() + 1e-8)
        
        # Rename columns
        df = df.rename(columns={'Close': 'close', 'Volume': 'volume'})
        
        # Add asset ID
        df['asset_id'] = i
        df = df.reset_index()
        df = df.rename(columns={'Date': 'date'})
        
        data_frames.append(df)
    
    # Combine
    combined = pd.concat(data_frames, ignore_index=True)
    combined = combined.set_index(['date', 'asset_id'])
    combined = combined.fillna(0)
    
    print(f"  Total records: {len(combined)}")
    
    return combined


def main():
    parser = argparse.ArgumentParser(description="Train multi-asset portfolio SAC agent")
    parser.add_argument("--config", type=str, default="sac_trading/config/multi_asset.yaml", help="Config file")
    parser.add_argument("--output", type=str, default="./models/multi_asset", help="Output directory")
    
    args = parser.parse_args()
    
    print("="*60)
    print("Multi-Asset Portfolio SAC - Training")
    print("="*60)
    
    # Load config
    print("\n1. Loading configuration...")
    with open(args.config, 'r') as f:
        config = yaml.safe_load(f)
    
    env_cfg = config['environment']
    agent_cfg = config['agent']
    train_cfg = config['training']
    data_cfg = config['data']
    
    # Create portfolio config
    portfolio_config = PortfolioConfig(
        n_assets=env_cfg['n_assets'],
        initial_capital=env_cfg['initial_capital'],
        max_position_per_asset=env_cfg['max_position_per_asset'],
        min_cash_fraction=env_cfg['min_cash_fraction'],
        max_leverage=env_cfg['max_leverage'],
        commission=env_cfg['commission'],
        slippage=env_cfg['slippage'],
        volatility_penalty=env_cfg['volatility_penalty'],
        turnover_penalty=env_cfg['turnover_penalty'],
        concentration_penalty=env_cfg['concentration_penalty'],
        drawdown_penalty=env_cfg['drawdown_penalty'],
        drawdown_threshold=env_cfg['drawdown_threshold'],
        state_features_per_asset=env_cfg['state_features_per_asset'],
    )
    
    print(f"  Assets: {portfolio_config.n_assets}")
    print(f"  Max position per asset: {portfolio_config.max_position_per_asset*100:.0f}%")
    print(f"  Min cash: {portfolio_config.min_cash_fraction*100:.0f}%")
    
    # Load data
    print("\n2. Loading market data...")
    data = prepare_multi_asset_data(
        data_cfg['symbols'][:portfolio_config.n_assets],
        data_cfg['start_date'],
        data_cfg['end_date']
    )
    
    # Split data
    dates = data.index.get_level_values(0).unique().sort_values()
    train_end = int(len(dates) * data_cfg['train_ratio'])
    val_end = int(len(dates) * (data_cfg['train_ratio'] + data_cfg['val_ratio']))
    
    train_dates = dates[:train_end]
    val_dates = dates[train_end:val_end]
    
    train_data = data.loc[data.index.get_level_values(0).isin(train_dates)]
    val_data = data.loc[data.index.get_level_values(0).isin(val_dates)]
    
    print(f"  Train: {len(train_dates)} days")
    print(f"  Val: {len(val_dates)} days")
    
    # Create environments
    print("\n3. Creating environments...")
    train_env = MultiAssetSACEnv(train_data, portfolio_config)
    val_env = MultiAssetSACEnv(val_data, portfolio_config)
    
    print(f"  State dim: {train_env.observation_space.shape[0]}")
    print(f"  Action dim: {train_env.action_space.shape[0]}")
    
    # Create agent
    print("\n4. Creating SAC agent...")
    agent = SACTradingAgent(
        train_env,
        learning_rate=agent_cfg['learning_rate'],
        buffer_size=agent_cfg['buffer_size'],
        batch_size=agent_cfg['batch_size'],
        gamma=agent_cfg['gamma'],
        tau=agent_cfg['tau'],
        ent_coef=agent_cfg['ent_coef'],
        policy_kwargs={'net_arch': agent_cfg['network']['net_arch']},
        tensorboard_log="./logs/multi_asset"
    )
    
    # Setup callbacks
    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    eval_callback = EvalCallback(
        val_env,
        best_model_save_path=str(output_dir),
        log_path=str(output_dir),
        eval_freq=train_cfg['eval_freq'],
        deterministic=True,
        n_eval_episodes=5
    )
    
    metrics_callback = TradingMetricsCallback()
    
    # Train
    print(f"\n5. Training for {train_cfg['total_timesteps']:,} timesteps...")
    agent.train(
        total_timesteps=train_cfg['total_timesteps'],
        callback=[eval_callback, metrics_callback],
        log_interval=train_cfg['log_interval']
    )
    
    # Save final model
    final_path = output_dir / "sac_portfolio_final"
    agent.save(str(final_path))
    
    print(f"\n{'='*60}")
    print(f"✅ Training complete!")
    print(f"   Model: {final_path}")
    print(f"   Logs: ./logs/multi_asset")
    print(f"{'='*60}")


if __name__ == "__main__":
    main()
