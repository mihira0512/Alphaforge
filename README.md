# RL Trading System - Complete Production Package

[![Tests](https://img.shields.io/badge/tests-passing-brightgreen)]()
[![Python](https://img.shields.io/badge/python-3.9+-blue)]()
[![License](https://img.shields.io/badge/license-MIT-green)]()

Modern reinforcement learning framework for algorithmic trading with production-ready components.

## 🎯 Features

### Core Capabilities
- **Environments**: Single-asset & multi-asset portfolio trading
- **Rewards**: Production reward functions with risk control
- **Agents**: PPO (Stable-Baselines3) with custom callbacks
- **Data**: Yahoo Finance integration + technical indicators
- **Metrics**: 20+ performance/risk/stability metrics
- **Evaluation**: Automated HTML reports with visualizations

### Production Features
- ✅ Type-safe configuration (dataclasses)
- ✅ Comprehensive test suite (pytest)
- ✅ CLI tools (train/evaluate)
- ✅ Multiple reward strategies
- ✅ Transaction costs & slippage
- ✅ Risk-aware state representation
- ✅ Correlation-based diversification

## 🚀 Quick Start

### Installation

```bash
# Clone repository
git clone <repo-url>
cd FinRL-master

# Install package
pip install -e .

# Or install requirements
pip install -r requirements.txt
```

### Train Agent

```bash
# Basic training
python scripts/train.py --config rltrading/configs/baseline_ppo.yaml

# Risk-aware training
python scripts/train.py --config rltrading/configs/risk_aware_ppo.yaml

# Multi-asset portfolio
python scripts/train.py --config rltrading/configs/multi_asset_portfolio.yaml
```

### Evaluate

```bash
python scripts/evaluate.py \
  --model ./runs/final_model \
  --data-start 2024-01-01 \
  --data-end 2024-12-31 \
  --output-dir ./eval_results
```

## 📁 Project Structure

```
rltrading/
├── env/                    # Trading environments
│   ├── trading_env.py      # Single-asset vectorized env
│   ├── multi_asset_env.py  # Portfolio optimization
│   ├── reward_functions.py # Production reward functions
│   └── __init__.py
├── agents/                 # RL agents
│   ├── base_agent.py       # Abstract base class
│   ├── ppo_agent.py        # PPO (Stable-Baselines3)
│   └── __init__.py
├── data/                   # Data pipeline
│   ├── loader.py           # Yahoo Finance + preprocessing
│   └── __init__.py
├── training/               # Training utilities
│   ├── trainer.py          # Training orchestration
│   └── __init__.py
├── evaluation/             # Metrics & visualization
│   ├── metrics.py          # 20+ trading metrics
│   ├── visualizer.py       # 7 plot types
│   ├── reporter.py         # HTML report generator
│   └── __init__.py
└── configs/                # YAML configurations
    ├── baseline_ppo.yaml
    ├── risk_aware_ppo.yaml
    └── multi_asset_portfolio.yaml

scripts/
├── train.py                # Training CLI
└── evaluate.py             # Evaluation CLI

tests/
├── test_env.py             # Environment tests
├── test_agents.py          # Agent tests
└── __init__.py
```

## 💻 Usage Examples

### Basic Training

```python
from rltrading.env import TradingEnv, TradingEnvConfig
from rltrading.agents import PPOAgent
from rltrading.data import load_market_data

# Load data
data = load_market_data(['SPY'], '2020-01-01', '2023-12-31')

# Create environment
env = TradingEnv(data, TradingEnvConfig(n_assets=1))

# Train agent
agent = PPOAgent(env, learning_rate=0.0003)
agent.train(total_timesteps=100000)

# Evaluate
obs, _ = env.reset()
for _ in range(100):
    action, _ = agent.predict(obs, deterministic=True)
    obs, reward, done, _, info = env.step(action)
    print(f"Portfolio: ${info['portfolio_value']:,.2f}")
    if done:
        break
```

### Risk-Aware Training

```python
from rltrading.env import ProductionRewardFunction, RewardConfig

# Create risk-aware reward
reward_config = RewardConfig(
    volatility_penalty=0.5,
    drawdown_penalty=1.0,
    turnover_penalty=0.1
)
reward_fn = ProductionRewardFunction(reward_config)

# Create environment with custom reward
env = TradingEnv(
    data,
    TradingEnvConfig(n_assets=1),
    reward_function=reward_fn
)
```

### Multi-Asset Portfolio

```python
from rltrading.env.multi_asset_env import MultiAssetEnv, MultiAssetConfig

# Load multiple assets
data = load_market_data(
    ['SPY', 'QQQ', 'TLT', 'GLD', 'IWM'],
    '2020-01-01', '2023-12-31'
)

# Create portfolio environment
config = MultiAssetConfig(
    n_assets=5,
    max_position_per_asset=0.3,
    min_assets_held=3
)
env = MultiAssetEnv(data, config)

# Train portfolio agent
agent = PPOAgent(env)
agent.train(total_timesteps=500000)
```

## 🧪 Testing

```bash
# Run all tests
pytest tests/ -v

# Run with coverage
pytest tests/ --cov=rltrading --cov-report=html

# Run specific test file
pytest tests/test_env.py -v
```

## 📊 Configuration

All experiments are configured via YAML files. Example:

```yaml
experiment:
  name: "my_experiment"
  seed: 42

env:
  n_assets: 1
  initial_capital: 100000
  commission_pct: 0.001

agent:
  algorithm: "PPO"
  params:
    learning_rate: 0.0003
    n_steps: 2048

training:
  total_timesteps: 100000
  save_freq: 10000
```

## 📈 Metrics & Evaluation

The system automatically calculates:

**Performance Metrics** (6):
- Total return, annualized return, Sharpe, Sortino, Calmar, Omega

**Risk Metrics** (7):
- Max drawdown, VaR, CVaR, volatility, drawdown duration, tail ratio

**Stability Metrics** (5):
- Win rate, profit factor, R², recovery factor, Ulcer index

**Visualizations** (7):
- Equity curve, drawdown, distribution, rolling metrics, heatmap, learning curve

## 🛠️ Development

```bash
# Install in development mode
pip install -e ".[dev]"

# Run linting
flake8 rltrading/
black rltrading/

# Type checking
mypy rltrading/
```

## 📚 Documentation

See artifact guides in `.gemini/antigravity/brain/` for detailed documentation:
- `architecture_design.md` - System architecture
- `reward_design_guide.md` - Reward function engineering  
- `metrics_guide.md` - Metrics system overview
- `experiment_runner_guide.md` - Experiment management

## 🤝 Contributing

1. Fork the repository
2. Create feature branch (`git checkout -b feature/amazing-feature`)
3. Commit changes (`git commit -m 'Add amazing feature'`)
4. Push to branch (`git push origin feature/amazing-feature`)
5. Open Pull Request

## 📝 License

MIT License - see LICENSE file for details

## 🙏  Acknowledgments

- Built with [Stable-Baselines3](https://github.com/DLR-RM/stable-baselines3)
- Uses [Gymnasium](https://github.com/Farama-Foundation/Gymnasium) API
- Data from [yfinance](https://github.com/ranaroussi/yfinance)

---

**Status**: Production-ready ✅ | **Version**: 1.0.0  | **Python**: 3.9+
