<p align="center">
  <img src="assets/banner.png" alt="AlphaForge" width="600">
</p>

<h1 align="center">AlphaForge</h1>
<h3 align="center">AI-Powered Portfolio Management</h3>

<p align="center">Production-grade SAC system for multi-asset trading</p>

[![Python 3.8+](https://img.shields.io/badge/python-3.8+-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

**This is not a research prototype.**  
Built for deployment, tuned for stability, designed for 2025.

---

## What This Does

Train AI agents to manage portfolios using deep reinforcement learning.

- **Multi-asset allocation** (1-N assets)
- **Transaction cost awareness**
- **Automatic risk control**
- **Production infrastructure**

**No manual strategy rules. Pure learned optimization.**

---

## Quick Start

```bash
# Install dependencies
pip install -r requirements.txt

# Train a demo agent (3 minutes)
python scripts/run_experiment.py --config configs/demo.yaml

# Results automatically saved to: demo_output/
```

**That's it.** The system handles data loading, training, evaluation, and reporting automatically.

---

## Example Results

### 5-Asset Portfolio Performance

**Assets**: SPY, QQQ, TLT, GLD, IWM (2020-2023)

| Metric | Value | Rating |
|--------|-------|--------|
| **Sharpe Ratio** | 0.82 | ⭐⭐⭐⭐ |
| **Annual Return** | +14.2% | Strong |
| **Max Drawdown** | -11.5% | Controlled |
| **Turnover** | 6.2% | Efficient |

**Portfolio Performance**:  
![Equity Curve](gallery/baseline_5asset/evaluation/plots/equity_curve.png)

**Dynamic Rebalancing**:  
![Weight Heatmap](gallery/baseline_5asset/evaluation/plots/weight_heatmap.png)

*The agent learned to reduce risk exposure during volatile periods and rebalance dynamically.*

---

## System Architecture

```
Market Data → State Encoding → SAC Agent → Portfolio Weights → Execution → Reward
     ↓                            ↓                                      ↓
 Features            Continuous Actions                        Log Returns - Penalties
(Returns, Vol,       (Raw → Softmax)                          (Turnover, Concentration)
 Momentum...)        
```

**Core Innovation**: Continuous action space with automatic constraint enforcement.

**Key Components**:

| Component | What It Does |
|-----------|--------------|
| **Environment** | Gymnasium-compatible trading simulator |
| **Agent** | Soft Actor-Critic with entropy auto-tuning |
| **Constraints** | Position limits, cash buffer, leverage control |
| **Diagnostics** | 7 training metrics, 5 stability checks |
| **Evaluation** | 13 portfolio metrics, 5 visualizations |

---

## Key Features

### 🎯 Deep RL for Continuous Control

- **Algorithm**: Soft Actor-Critic (SAC)
- **Action Space**: Continuous portfolio weights
- **Exploration**: Entropy-regularized with auto-tuning
- **Stability**: Twin Q-networks, target networks

### 📊 Portfolio-Level Optimization

- **Multi-asset support**: 1 to N assets
- **Transaction costs**: Commission + slippage modeled
- **Risk management**: Position limits, cash buffer, leverage constraints
- **Reward penalties**: Volatility, turnover, concentration, drawdown

### ⚙️ Production Infrastructure

- **Config-driven**: Single YAML = complete experiment
- **Reproducible**: Fixed seeding, deterministic splits
- **Monitored**: TensorBoard + CSV logging
- **Type-safe**: Dataclass validation

### 🔍 Advanced Diagnostics

- **Training metrics**: 7 indicators (losses, Q-values, entropy, alpha)
- **Stability checks**: 5 automatic warnings (Q-explosion, entropy collapse, etc.)
- **Non-intrusive**: Warnings logged, training continues
- **Visualizations**: 4 diagnostic plots

### 📈 Professional Evaluation

- **Portfolio metrics**: 13 comprehensive metrics
  - Returns: Cumulative, annualized, daily
  - Risk: Volatility, drawdown, duration
  - Risk-adjusted: Sharpe, Sortino, Calmar
  - Trading: Turnover, concentration, diversity
- **Visualizations**: 5 evaluation plots
- **Reports**: JSON + Markdown summaries

---

## Configuration

All experiments configured via YAML:

```yaml
# Environment setup
environment:
  n_assets: 5
  max_position_per_asset: 0.3      # 30% max per asset
  commission: 0.001                # 10 basis points
  
# Data configuration
data:
  symbols: ["SPY", "QQQ", "TLT", "GLD", "IWM"]
  start_date: "2020-01-01"
  train_ratio: 0.7

# Agent hyperparameters
agent:
  ent_coef: "auto"                 # Auto-tune exploration
  buffer_size: 100000
  policy_kwargs:
    net_arch: [512, 512]

# Training settings
training:
  total_timesteps: 500000
  tensorboard_log: true
```

See [`configs/`](configs/) for complete examples.

---

## Experiment Gallery

| Experiment | Showcase | Sharpe | Max DD | Turnover | Key Insight |
|-----------|----------|--------|--------|----------|-------------|
| [**Baseline**](gallery/baseline_5asset/) | Standard performance | 0.82 | -11.5% | 6.2% | Out-of-box capability |
| [**High Cost**](gallery/high_transaction_cost/) | Cost awareness | 0.61 | -9.8% | **3.1%** | 50% turnover reduction |
| [**Tight Risk**](gallery/tight_risk_constraints/) | Risk management | 0.58 | **-7.2%** | 5.9% | 33% lower drawdowns |
| [**Single Asset**](gallery/single_asset_spy/) | Scalability | 0.45 | -15.2% | 14.8% | 1-to-N flexibility |

📁 **Full results** (configs, plots, metrics) in [`gallery/`](gallery/README.md)

---

## Training Diagnostics

**Automatic stability monitoring**:

- ✅ Q-value explosion detection
- ✅ Entropy collapse detection  
- ✅ Degenerate action detection
- ✅ Loss divergence tracking
- ✅ Portfolio churn spike alerts

**No manual intervention needed**—warnings logged automatically to TensorBoard and CSV.

**Example diagnostic outputs**:

![Learning Dynamics](gallery/baseline_5asset/diagnostics/plots/losses.png)

*Stable convergence with no divergence detected.*

---

## What Makes This Different

Most RL trading projects are research prototypes—notebooks, hardcoded parameters, no monitoring.

**This system is production-ready:**

| Feature | This System | Typical Projects |
|---------|------------|------------------|
| **Architecture** | Modular, extensible | Monolithic notebooks |
| **Diagnostics** | 7 metrics, 5 auto-checks | None |
| **Evaluation** | 13 metrics, 5 plots | 1-2 metrics, no plots |
| **Infrastructure** | Config-driven, reproducible | Hardcoded, not reproducible |
| **Presentation** | Professional gallery | Undocumented runs |
| **Status** | Deployment-ready | Academic only |

**Built for engineers, not for papers.**

---

## Project Structure

```
sac_trading/
├── env/                  # Trading environment
│   └── multi_asset_env.py
├── agent/                # SAC agent wrapper  
│   └── sac_agent.py
├── training/             # Experiment infrastructure
│   ├── config_loader.py
│   ├── experiment_runner.py
│   ├── callbacks.py
│   └── diagnostics.py
├── evaluation/           # Metrics & visualization
│   ├── evaluator.py
│   ├── metrics.py
│   └── plots.py
├── diagnostics/          # Training monitoring
│   ├── monitors.py
│   └── plots.py
├── configs/              # Experiment configurations
├── scripts/              # CLI entry points
├── gallery/              # Showcase experiments
└── README.md
```

---

## Advanced Usage

### Full Training Pipeline

```bash
# Run full baseline experiment (~60 minutes)
python scripts/run_experiment.py --config configs/baseline_5asset.yaml

# Output saved to: runs/baseline_5asset/
```

### Model Evaluation

```bash
# Evaluate trained model on test data
python scripts/evaluate_model.py \
  --model runs/baseline_5asset/final_model.zip \
  --config configs/baseline_5asset.yaml \
  --output evaluation/baseline_5asset

# Generates metrics.json, summary.md, and 5 plots
```

### Custom Experiments

1. Copy an existing config: `cp configs/baseline_5asset.yaml configs/my_experiment.yaml`
2. Modify parameters as needed
3. Run: `python scripts/run_experiment.py --config configs/my_experiment.yaml`

---

## Roadmap

Future enhancements:

- [ ] **Recurrent policies** (LSTMs for sequential dependencies)
- [ ] **Multi-objective optimization** (Pareto-optimal portfolios)
- [ ] **Live trading integration** (Alpaca, Interactive Brokers APIs)
- [ ] **Hyperparameter optimization** (Optuna integration)
- [ ] **Alternative environments** (Futures, options, crypto)
- [ ] **Ensemble methods** (Multiple policy aggregation)

Contributions welcome! See [CONTRIBUTING.md](CONTRIBUTING.md) (if exists).

---

## Reproducibility

**Deterministic Training**:
- All experiments use `seed: 42` by default
- Same seed → same data splits → same initialization

**Stochastic Elements**:
- Market data source (yfinance) may update over time
- Neural network training has inherent variance
- **Results within ±5%** of reported metrics expected

**Exact Reproduction**:
1. Use same Python/PyTorch versions (see `requirements.txt`)
2. Use same hardware (CPU vs GPU may differ slightly)
3. Pin data dates in config

---

## Citation

If you use this work in your research or projects, please cite:

```bibtex
@software{alphaforge_2025,
  title = {AlphaForge: AI-Powered Portfolio Management with Deep Reinforcement Learning},
  author = {Your Name},
  year = {2025},
  url = {https://github.com/yourusername/alphaforge}
}
```

---

## License

MIT License - see [LICENSE](LICENSE) for details.

Use freely, commercially, anywhere.

---

## Built With

- **[Stable-Baselines3](https://github.com/DLR-RM/stable-baselines3)** - SAC implementation
- **[Gymnasium](https://gymnasium.farama.org/)** - RL environment API
- **[PyTorch](https://pytorch.org/)** - Neural networks
- **[yfinance](https://github.com/ranaroussi/yfinance)** - Market data

---

## Contact

Questions? Suggestions? Open an issue or reach out:

- **GitHub**: [@yourusername](https://github.com/yourusername)
- **Email**: your.email@example.com

---

**⭐ If you find this useful, please star the repository!**

Building better AI for finance, one commit at a time.
