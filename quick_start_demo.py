"""
Quick Start Demo Script

Demonstrates the complete workflow:
1. Download data
2. Preprocess data
3. Create environment
4. Train baseline agent
5. Evaluate and print metrics

This script provides a minimal working example for MSc research.
"""

import numpy as np
import warnings
warnings.filterwarnings('ignore')

# Import framework components
from config.env_config import EnvironmentConfig
from config.agent_config import AgentConfig
from data.acquisition import download_data, split_data
from data.preprocessing import DataPreprocessor
from environments.trading_env import TradingEnvironment
from agents.ppo_agent import PPOTradingAgent
from evaluation.metrics import compute_all_metrics, print_metrics
from utils.reproducibility import set_global_seed


def main():
    """Run quick start demo."""
    print("="*80)
    print("Risk-Aware Deep RL Trading Framework - Quick Start Demo")
    print("="*80)
    
    # Set seed for reproducibility
    SEED = 42
    set_global_seed(SEED)
    print(f"\n✓ Global seed set to {SEED}")
    
    # ====================
    # 1. Configuration
    # ====================
    print("\n" + "="*80)
    print("1. CONFIGURATION")
    print("="*80)
    
    env_config = EnvironmentConfig(
        tickers=["SPY", "TLT", "GLD"],  # Stocks, Bonds, Gold
        start_date="2018-01-01",
        end_date="2023-12-31",
        episode_length=126,  # ~6 months per episode (half year)
        transaction_cost_pct=0.001,  # 10 bps
        reward_type="baseline",  # Start with baseline
        use_technical_indicators=True,
        seed=SEED
    )
    
    agent_config = AgentConfig(
        total_timesteps=10_000,  # Quick demo (use 500k for real training)
        eval_freq=2_000,
        save_freq=5_000,
        learning_rate=3e-4,
        n_steps=512,  # Smaller for demo
        batch_size=64,
        seed=SEED
    )
    
    print(f"✓ Environment configured: {env_config.n_assets} assets, {env_config.reward_type} reward")
    print(f"✓ Agent configured: PPO with {agent_config.total_timesteps:,} timesteps")
    
    # ====================
    # 2. Data Acquisition
    # ====================
    print("\n" + "="*80)
    print("2. DATA ACQUISITION")
    print("="*80)
    
    try:
        data = download_data(
            tickers=env_config.tickers,
            start_date=env_config.start_date,
            end_date=env_config.end_date
        )
        print(f"✓ Downloaded {len(data)} data points")
    except Exception as e:
        print(f"Error downloading data: {e}")
        print("Using synthetic data for demo...")
        # Create synthetic data as fallback
        dates = pd.date_range(start=env_config.start_date, end=env_config.end_date, freq='D')
        data = create_synthetic_data(env_config.tickers, dates)
    
    # Split data
    train_data, val_data, test_data = split_data(
        data,
        train_ratio=env_config.train_ratio,
        val_ratio=env_config.val_ratio,
        test_ratio=env_config.test_ratio
    )
    
    # ====================
    # 3. Preprocessing
    # ====================
    print("\n" + "="*80)
    print("3. DATA PREPROCESSING")
    print("="*80)
    
    preprocessor = DataPreprocessor(lookback_window=env_config.lookback_window)
    preprocessor.fit(train_data)
    
    train_processed = preprocessor.preprocess(
        train_data,
        compute_indicators=env_config.use_technical_indicators,
        normalize=env_config.normalize_features
    )
    val_processed = preprocessor.preprocess(val_data, compute_indicators=True, normalize=True)
    test_processed = preprocessor.preprocess(test_data, compute_indicators=True, normalize=True)
    
    print(f"✓ Data preprocessed")
    print(f"  Train: {len(train_processed)} samples")
    print(f"  Val:   {len(val_processed)} samples")
    print(f"  Test:  {len(test_processed)} samples")
    
    # ====================
    # 4. Create Environment
    # ====================
    print("\n" + "="*80)
    print("4. ENVIRONMENT SETUP")
    print("="*80)
    
    train_env = TradingEnvironment(train_processed, env_config, mode="train")
    val_env = TradingEnvironment(val_processed, env_config, mode="val")
    
    print(f"✓ Environments created")
    
    # ====================
    # 5. Create Agent
    # ====================
    print("\n" + "="*80)
    print("5. AGENT INITIALIZATION")
    print("="*80)
    
    agent = PPOTradingAgent(
        env=train_env,
        config=agent_config,
        tensorboard_log="./logs/demo"
    )
    
    print(f"✓ PPO agent ready")
    
    # ====================
    # 6. Train Agent
    # ====================
    print("\n" + "="*80)
    print("6. TRAINING")
    print("="*80)
    
    agent.train(
        total_timesteps=agent_config.total_timesteps,
        eval_env=val_env,
        checkpoint_dir="./models/demo"
    )
    
    print(f"✓ Training complete")
    
    # ====================
    # 7. Evaluate
    # ====================
    print("\n" + "="*80)
    print("7. EVALUATION")
    print("="*80)
    
    results = agent.evaluate(val_env, n_episodes=5, deterministic=True)
    
    print_metrics(results['metrics'], title="Validation Set Performance")
    
    # ====================
    # 8. Save Model
    # ====================
    print("\n" + "="*80)
    print("8. MODEL PERSISTENCE")
    print("="*80)
    
    agent.save("./models/demo/final_model")
    print(f"✓ Model saved")
    
    print("\n" + "="*80)
    print("DEMO COMPLETE")
    print("="*80)
    print("\nNext steps:")
    print("  1. Experiment with different reward types (volatility, drawdown)")
    print("  2. Train for longer (500k timesteps)")
    print("  3. Run hyperparameter search")
    print("  4. Compare strategies on test set")
    print("  5. Analyze results in Jupyter notebook")
    print("\nSee notebooks/01_data_exploration.ipynb for interactive analysis")
    

def create_synthetic_data(tickers, dates):
    """Create synthetic data for demo if download fails."""
    import pandas as pd
    np.random.seed(42)
    
    data_list = []
    for ticker in tickers:
        n = len(dates)
        returns = np.random.normal(0.0005, 0.01, n)
        prices = 100 * np.exp(np.cumsum(returns))
        
        df = pd.DataFrame({
            'Open': prices * (1 + np.random.normal(0, 0.001, n)),
            'High': prices * (1 + np.abs(np.random.normal(0, 0.005, n))),
            'Low': prices * (1 - np.abs(np.random.normal(0, 0.005, n))),
            'Close': prices,
            'Volume': np.random.randint(1e6, 1e8, n),
            'Ticker': ticker
        }, index=dates)
        
        data_list.append(df)
    
    combined = pd.concat(data_list, keys=tickers, names=['Ticker', 'Date'])
    combined = combined.reset_index().set_index(['Date', 'Ticker'])
    
    return combined


if __name__ == "__main__":
    import pandas as pd
    main()
