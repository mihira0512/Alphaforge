"""Experiment runner for SAC trading experiments."""

import shutil
from pathlib import Path
import pandas as pd
import numpy as np
import yfinance as yf
from typing import Tuple

from sac_trading.env.multi_asset_env import MultiAssetSACEnv, PortfolioConfig
from sac_trading.agent import SACTradingAgent
from sac_trading.training.config_loader import ConfigLoader
from sac_trading.training.callbacks import TradingMetricsCallback
from sac_trading.utils.seeding import set_global_seeds

from stable_baselines3.common.callbacks import EvalCallback, CheckpointCallback
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize


class ExperimentRunner:
    """
    Run a complete SAC trading experiment from config.
    
    Orchestrates:
    - Data loading
    - Environment creation
    - Agent initialization
    - Training with callbacks
    - Model checkpointing
    """
    
    def __init__(self, config_path: str):
        """
        Initialize experiment runner.
        
        Args:
            config_path: Path to YAML config file
        """
        self.config_path = Path(config_path)
        
        # Load configuration
        print("Loading configuration...")
        self.exp_cfg, self.env_cfg, self.data_cfg, self.agent_cfg, self.train_cfg = \
            ConfigLoader.load(config_path)
        
        # Setup output directory
        self.output_dir = Path(self.exp_cfg.output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        
        # Save config copy
        shutil.copy(config_path, self.output_dir / "config.yaml")
        
        print(f"Experiment: {self.exp_cfg.name}")
        print(f"Output: {self.output_dir}")
    
    def prepare_data(self) -> Tuple[pd.DataFrame, pd.DataFrame]:
        """
        Load and prepare market data.
        
        Returns:
            Tuple of (train_data, val_data)
        """
        print("\nPreparing data...")
        
        # Select symbols
        symbols = self.data_cfg.symbols[:self.env_cfg.n_assets]
        print(f"  Symbols: {symbols}")
        
        data_frames = []
        
        for i, symbol in enumerate(symbols):
            print(f"  Loading {symbol}...")
            
            # Download data
            df = yf.download(
                symbol,
                start=self.data_cfg.start_date,
                end=self.data_cfg.end_date,
                progress=False
            )
            
            if df.empty:
                raise ValueError(f"No data for {symbol}")
            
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
        
        # Combine all assets
        combined = pd.concat(data_frames, ignore_index=True)
        combined = combined.set_index(['date', 'asset_id'])
        combined = combined.fillna(0)
        
        print(f"  Total records: {len(combined)}")
        
        # Split data
        dates = combined.index.get_level_values(0).unique().sort_values()
        train_end = int(len(dates) * self.data_cfg.train_ratio)
        val_end = int(len(dates) * (self.data_cfg.train_ratio + self.data_cfg.val_ratio))
        
        train_dates = dates[:train_end]
        val_dates = dates[train_end:val_end]
        
        train_data = combined.loc[combined.index.get_level_values(0).isin(train_dates)]
        val_data = combined.loc[combined.index.get_level_values(0).isin(val_dates)]
        
        print(f"  Train: {len(train_dates)} days")
        print(f"  Val: {len(val_dates)} days")
        
        return train_data, val_data
    
    def create_environment(self, data: pd.DataFrame, normalize: bool = True):
        """
        Create environment from config.
        
        Args:
            data: Market data
            normalize: Whether to normalize observations
            
        Returns:
            Environment (possibly wrapped)
        """
        # Create portfolio config from environment config
        portfolio_config = PortfolioConfig(
            n_assets=self.env_cfg.n_assets,
            initial_capital=self.env_cfg.initial_capital,
            max_position_per_asset=self.env_cfg.max_position_per_asset,
            min_cash_fraction=self.env_cfg.min_cash_fraction,
            max_leverage=self.env_cfg.max_leverage,
            commission=self.env_cfg.commission,
            slippage=self.env_cfg.slippage,
            volatility_penalty=self.env_cfg.volatility_penalty,
            turnover_penalty=self.env_cfg.turnover_penalty,
            concentration_penalty=self.env_cfg.concentration_penalty,
            drawdown_penalty=self.env_cfg.drawdown_penalty,
            drawdown_threshold=self.env_cfg.drawdown_threshold,
            state_features_per_asset=self.env_cfg.state_features_per_asset,
        )
        
        # Create base environment
        env = MultiAssetSACEnv(data, portfolio_config)
        
        # Optional: Normalize observations (SAC stability)
        if normalize and self.env_cfg.normalize_observations:
            env = DummyVecEnv([lambda: env])
            env = VecNormalize(
                env,
                norm_obs=True,
                norm_reward=False,  # Rewards already clipped
                clip_obs=10.0,
                gamma=self.agent_cfg.gamma
            )
        
        return env
    
    def create_agent(self, env):
        """
        Create SAC agent from config.
        
        Args:
            env: Training environment
            
        Returns:
            SAC agent
        """
        return SACTradingAgent(
            env,
            learning_rate=self.agent_cfg.learning_rate,
            buffer_size=self.agent_cfg.buffer_size,
            batch_size=self.agent_cfg.batch_size,
            gamma=self.agent_cfg.gamma,
            tau=self.agent_cfg.tau,
            ent_coef=self.agent_cfg.ent_coef,
            policy_kwargs=self.agent_cfg.policy_kwargs,
            tensorboard_log=str(self.output_dir / "tensorboard") if self.train_cfg.tensorboard_log else None,
            verbose=1
        )
    
    def setup_callbacks(self, val_env):
        """
        Setup training callbacks.
        
        Args:
            val_env: Validation environment
            
        Returns:
            List of callbacks
        """
        callbacks = []
        
        # Evaluation callback
        eval_callback = EvalCallback(
            val_env,
            best_model_save_path=str(self.output_dir / "checkpoints"),
            log_path=str(self.output_dir / "eval"),
            eval_freq=self.train_cfg.eval_freq,
            n_eval_episodes=self.train_cfg.n_eval_episodes,
            deterministic=True,
            render=False,
            verbose=1
        )
        callbacks.append(eval_callback)
        
        # Checkpoint callback
        if self.train_cfg.save_freq > 0:
            checkpoint_callback = CheckpointCallback(
                save_freq=self.train_cfg.save_freq,
                save_path=str(self.output_dir / "checkpoints"),
                name_prefix="sac_model",
                save_vecnormalize=True
            )
            callbacks.append(checkpoint_callback)
        
        # Trading metrics callback
        metrics_callback = TradingMetricsCallback(verbose=0)
        callbacks.append(metrics_callback)
        
        return callbacks
    
    def run(self):
        """Run the complete experiment."""
        
        print("="*60)
        print(f"Starting Experiment: {self.exp_cfg.name}")
        print("="*60)
        
        # 1. Set seeds for reproducibility
        print("\n1. Setting random seeds...")
        set_global_seeds(self.exp_cfg.seed)
        print(f"   Seed: {self.exp_cfg.seed}")
        
        # 2. Prepare data
        train_data, val_data = self.prepare_data()
        
        # 3. Create environments
        print("\n3. Creating environments...")
        train_env = self.create_environment(train_data, normalize=True)
        val_env = self.create_environment(val_data, normalize=True)
        
        # Get dimensions
        if isinstance(train_env, VecNormalize):
            obs_shape = train_env.observation_space.shape[0]
            action_shape = train_env.action_space.shape[0]
        else:
            obs_shape = train_env.observation_space.shape[0]
            action_shape = train_env.action_space.shape[0]
        
        print(f"   State dim: {obs_shape}")
        print(f"   Action dim: {action_shape}")
        
        # 4. Create agent
        print("\n4. Creating SAC agent...")
        agent = self.create_agent(train_env)
        print(f"   Algorithm: {self.agent_cfg.algorithm}")
        print(f"   Learning rate: {self.agent_cfg.learning_rate}")
        print(f"   Buffer size: {self.agent_cfg.buffer_size:,}")
        print(f"   Batch size: {self.agent_cfg.batch_size}")
        
        # 5. Setup callbacks
        print("\n5. Setting up callbacks...")
        callbacks = self.setup_callbacks(val_env)
        print(f"   Callbacks: {len(callbacks)}")
        
        # 6. Train
        print(f"\n6. Training for {self.train_cfg.total_timesteps:,} timesteps...")
        print("-"*60)
        
        agent.train(
            total_timesteps=self.train_cfg.total_timesteps,
            callback=callbacks,
            log_interval=self.train_cfg.log_interval
        )
        
        print("-"*60)
        
        # 7. Save final model
        print("\n7. Saving final model...")
        final_path = self.output_dir / "final_model"
        agent.save(str(final_path))
        
        # Save normalization stats if used
        if isinstance(train_env, VecNormalize):
            train_env.save(str(self.output_dir / "vec_normalize.pkl"))
        
        print(f"   Model saved to: {final_path}")
        
        # 8. Summary
        print("\n" + "="*60)
        print("✅ Experiment Complete!")
        print("="*60)
        print(f"Experiment: {self.exp_cfg.name}")
        print(f"Output: {self.output_dir}")
        print(f"  - config.yaml")
        print(f"  - final_model.zip")
        print(f"  - checkpoints/")
        print(f"  - tensorboard/")
        print(f"  - eval/")
        print("="*60)
        
        return agent
