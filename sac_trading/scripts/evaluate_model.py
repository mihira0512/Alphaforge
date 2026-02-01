"""CLI entry point for model evaluation."""

import argparse
import sys
from pathlib import Path
import pandas as pd
import yfinance as yf

sys.path.insert(0, str(Path(__file__).parent.parent))

from sac_trading.evaluation.evaluator import Evaluator
from sac_trading.env import MultiAssetSACEnv, PortfolioConfig
from sac_trading.training.config_loader import ConfigLoader


def prepare_test_data(data_config, env_config):
    """Prepare test data for evaluation."""
    symbols = data_config.symbols[:env_config.n_assets]
    
    print(f"   └─ Assets: {', '.join(symbols)}")
    print(f"   └─ Loading market data...")
    
    data_frames = []
    for i, symbol in enumerate(symbols):
        print(f"      • {symbol}", end="", flush=True)
        df = yf.download(symbol, start=data_config.start_date, end=data_config.end_date, progress=False)
        
        if df.empty:
            raise ValueError(f"No data for {symbol}")
        
        # Features
        df['returns'] = df['Close'].pct_change()
        df['returns_5d'] = df['Close'].pct_change(5)
        df['returns_20d'] = df['Close'].pct_change(20)
        df['vol_20d'] = df['returns'].rolling(20).std()
        df['vol_60d'] = df['returns'].rolling(60).std()
        df['vol_ratio'] = df['vol_20d'] / (df['vol_60d'] + 1e-8)
        df['ma_20'] = df['Close'].rolling(20).mean()
        df['price_momentum'] = df['Close'] / (df['ma_20'] + 1e-8)
        df['volume_norm'] = (df['Volume'] - df['Volume'].mean()) / (df['Volume'].std() + 1e-8)
        
        df = df.rename(columns={'Close': 'close', 'Volume': 'volume'})
        df['asset_id'] = i
        df = df.reset_index().rename(columns={'Date': 'date'})
        
        data_frames.append(df)
        print(" ✓")
    
    # Combine
    combined = pd.concat(data_frames, ignore_index=True)
    combined = combined.set_index(['date', 'asset_id'])
    combined = combined.fillna(0)
    
    # Get test split
    dates = combined.index.get_level_values(0).unique().sort_values()
    train_val_end = int(len(dates) * (data_config.train_ratio + data_config.val_ratio))
    test_dates = dates[train_val_end:]
    
    test_data = combined.loc[combined.index.get_level_values(0).isin(test_dates)]
    
    print(f"   └─ Test period: {len(test_dates)} trading days")
    
    return test_data, symbols


def main():
    parser = argparse.ArgumentParser(description="Evaluate trained SAC trading model")
    parser.add_argument("--model", type=str, required=True, help="Path to model (.zip)")
    parser.add_argument("--config", type=str, required=True, help="Config used for training")
    parser.add_argument("--output", type=str, default="./evaluation", help="Output directory")
    parser.add_argument("--n-episodes", type=int, default=1, help="Number of episodes")
    parser.add_argument("--vec-normalize", type=str, help="Path to VecNormalize stats (.pkl)")
    
    args = parser.parse_args()
    
    print("\n" + "="*60)
    print("  ╔═══════════════════════════════════════════════════╗")
    print("  ║         ALPHAFORGE - MODEL EVALUATION             ║")
    print("  ╚═══════════════════════════════════════════════════╝")
    print("="*60)
    
    # Load config
    print("\n🔧 Loading configuration")
    print(f"   └─ Config: {Path(args.config).name}")
    _, env_config, data_config, _, _ = ConfigLoader.load(args.config)
    print("   └─ Loaded ✓")
    
    # Prepare test data
    print("\n📊 Preparing test data")
    test_data, symbols = prepare_test_data(data_config, env_config)
    
    # Create environment
    print("\n🎯 Creating evaluation environment")
    portfolio_config = PortfolioConfig(
        n_assets=env_config.n_assets,
        initial_capital=env_config.initial_capital,
        max_position_per_asset=env_config.max_position_per_asset,
        min_cash_fraction=env_config.min_cash_fraction,
        max_leverage=env_config.max_leverage,
        commission=env_config.commission,
        slippage=env_config.slippage,
        volatility_penalty=env_config.volatility_penalty,
        turnover_penalty=env_config.turnover_penalty,
        concentration_penalty=env_config.concentration_penalty,
        drawdown_penalty=env_config.drawdown_penalty,
        drawdown_threshold=env_config.drawdown_threshold,
        state_features_per_asset=env_config.state_features_per_asset,
    )
    
    env = MultiAssetSACEnv(test_data, portfolio_config)
    print(f"   └─ State dim: {env.observation_space.shape[0]} | Action dim: {env.action_space.shape[0]}")
    
    # Create evaluator
    print("\n🔍 Initializing evaluator")
    print(f"   └─ Model: {Path(args.model).name}")
    evaluator = Evaluator(
        model_path=args.model,
        output_dir=args.output,
        vec_normalize_path=args.vec_normalize
    )
    print("   └─ Model loaded ✓")
    
    # Run evaluation
    print(f"\n📈 Running evaluation ({args.n_episodes} episode{'s' if args.n_episodes > 1 else ''})")
    metrics = evaluator.evaluate(env, n_episodes=args.n_episodes, asset_names=symbols)
    
    # Print summary (using already-computed metrics)
    print("\n" + "="*60)
    print("  EVALUATION RESULTS")
    print("="*60)
    print(f"\n📊 Returns")
    print(f"   ├─ Cumulative: {metrics['returns']['cumulative_return']*100:+.2f}%")
    print(f"   └─ Annualized: {metrics['returns']['annualized_return']*100:+.2f}%")
    
    print(f"\n📈 Risk-Adjusted Performance")
    print(f"   ├─ Sharpe Ratio: {metrics['risk_adjusted']['sharpe_ratio']:.3f}")
    print(f"   └─ Sortino Ratio: {metrics['risk_adjusted']['sortino_ratio']:.3f}")
    
    print(f"\n📉 Risk Metrics")
    print(f"   ├─ Max Drawdown: {metrics['risk']['max_drawdown']*100:.2f}%")
    print(f"   └─ Volatility: {metrics['risk']['annualized_volatility']*100:.2f}%")
    
    print(f"\n💼 Trading Behavior")
    print(f"   ├─ Avg Turnover: {metrics['trading']['average_turnover']:.4f}")
    print(f"   └─ Concentration (HHI): {metrics['trading']['average_concentration_hhi']:.3f}")
    
    print("\n" + "="*60)
    print(f"✓  Evaluation complete")
    print(f"   └─ Results saved to: {args.output}/")
    print("="*60 + "\n")


if __name__ == "__main__":
    main()
