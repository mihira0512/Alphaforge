# AlphaForge: reinforcement-learning portfolio engine with risk analytics

AlphaForge trains reinforcement-learning agents to allocate a portfolio across several assets. It uses:
- **PPO** and **SAC** from Stable-Baselines3
- custom **Gymnasium** trading environments
- **risk-aware reward functions**
- an evaluation module with **20+ portfolio and risk metrics**

![Python](https://img.shields.io/badge/Python-3.8+-3776AB?logo=python&logoColor=white)
![Stable-Baselines3](https://img.shields.io/badge/RL-Stable--Baselines3-orange)
![Gymnasium](https://img.shields.io/badge/env-Gymnasium-blue)

## What's in this repository

| Path | What it is |
|---|---|
| [`rltrading/`](rltrading/) | **Main package (PPO).** Single- and multi-asset Gymnasium environments, reward functions, a PPO agent wrapper, a trainer with checkpoint and eval callbacks, and the evaluation suite (metric calculator, reporter, visualiser). YAML configs in `rltrading/configs/`. |
| [`sac_trading/`](sac_trading/) | **SAC variant** for continuous portfolio weights, with training diagnostics, callbacks, config loader, seeding utilities and evaluation scripts. See its [README](sac_trading/README.md). |
| `agents/`, `environments/`, `metrics/`, `experiments/`, `config/`, `configs/` | An earlier flat prototype of the same design, kept for reference |
| `tests/` | pytest tests for the environments and agents (~430 lines) |
| `FinRL-master/` | A vendored copy of the open-source [FinRL](https://github.com/AI4Finance-Foundation/FinRL) library (AI4Finance Foundation, MIT), kept for reference. **AlphaForge's code does not import it.** |

## How it works

1. **Data:** daily prices downloaded with `yfinance` for a list of tickers (`rltrading/data/loader.py`).
2. **Environment** (`rltrading/env/multi_asset_env.py`):
   - Observation: 6 market features per asset, pairwise correlations, current weights with portfolio statistics, and 4 risk measures.
   - Action: target portfolio weights.
   - Each step charges a transaction cost on turnover (0.1%) and caps turnover per step.
3. **Reward** (`rltrading/env/reward_functions.py`): log return minus penalties for volatility, drawdown, VaR, turnover, concentration and leverage, with clipping and normalisation (`ProductionRewardFunction`). Simpler `SimpleReturnReward` and rolling `SharpeReward` are available for comparison.
4. **Agents:** PPO (`rltrading/agents/ppo_agent.py`) and SAC (`sac_trading/agent/sac_agent.py`) on Stable-Baselines3.
5. **Evaluation** (`rltrading/evaluation/calculator.py`): 22 metrics in four groups:
   - Returns: total and annualised return.
   - Risk-adjusted: Sharpe, Sortino, Calmar and Omega ratios.
   - Risk: volatility, max drawdown and drawdown duration, VaR, CVaR, downside deviation, tail ratio, ulcer index.
   - Trading and learning: win rate, profit factor, stability, recovery factor, and RL training metrics such as reward improvement and sample efficiency.

## Quick start

```bash
git clone https://github.com/mihira0512/Alphaforge.git
cd Alphaforge
pip install -r requirements.txt
python quick_start_demo.py                       # small end-to-end demo
python run_experiment.py                         # PPO experiment (rltrading)
python sac_trading/train_portfolio.py --config sac_trading/config/multi_asset.yaml   # SAC
pytest tests/
```

## Results

No trained models or evaluation outputs are committed yet. To produce equity curves and the metrics report, run the commands above; outputs are written locally.

Planned next:
- commit one reproducible baseline run (config + metrics JSON + plots)
- compare PPO against SAC and an equal-weight benchmark

## Tech stack

Python · Stable-Baselines3 (PPO, SAC) · PyTorch · Gymnasium · pandas · NumPy · SciPy · yfinance · Matplotlib/Seaborn · PyYAML · pytest

## Credits

- [FinRL](https://github.com/AI4Finance-Foundation/FinRL) (AI4Finance Foundation, MIT) is vendored in `FinRL-master/` for reference only.
- RL algorithms come from [Stable-Baselines3](https://github.com/DLR-RM/stable-baselines3).

**Author:** Mihira Puja · [LinkedIn](https://www.linkedin.com/in/mihira051214) · [GitHub](https://github.com/mihira0512)

*Educational project, not investment advice.*
