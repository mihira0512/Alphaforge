# AlphaForge — Experiment Gallery

Experiment configurations for different market scenarios and constraints.

> Note: the figures in this gallery are not backed by run outputs committed to this repository. Treat them as expected ranges until a reproducible run is added.

---

## Quick Reference

| Experiment | What It Shows | Sharpe | Max DD | Turnover | HHI |
|-----------|---------------|--------|--------|---------|-----|
| [Baseline](#baseline-5-asset-portfolio) | Standard performance | ~0.8 | ~12% | ~6% | ~0.27 |
| [High Cost](#high-transaction-cost) | Cost-aware learning | ~0.6 | ~10% | ~3% | ~0.25 |
| [Tight Risk](#tight-risk-constraints) | Risk management | ~0.6 | ~8% | ~6% | ~0.22 |
| [Single Asset](#single-asset-spy) | Scalability | ~0.4 | ~15% | ~15% | 1.0 |

---

## Experiments

### Baseline (5-Asset Portfolio)

**Config**: [`baseline_5asset.yaml`](../configs/baseline_5asset.yaml)

**Market Setup**:
- **Assets**: SPY, QQQ, TLT, GLD, IWM
- **Period**: 2020-2023
- **Costs**: 10 bps commission, 5 bps slippage

**Environment**:
- Position limit: 30% per asset
- Min cash: 5%
- Standard penalties

**Purpose**: Demonstrate out-of-box performance with default parameters

**Expected Results**:
- **Sharpe Ratio**: 0.6-1.0
- **Max Drawdown**: 10-15%
- **Annual Return**: 10-15%
- **Turnover**: 5-10%
- **Concentration (HHI)**: 0.20-0.30

**Showcase Value**: *"This is what the system delivers without tuning"*

**Run Command**:
```bash
python scripts/run_experiment.py --config configs/baseline_5asset.yaml
```

---

### High Transaction Cost

**Config**: [`high_transaction_cost.yaml`](../configs/high_transaction_cost.yaml)

**Modification from Baseline**:
```yaml
environment:
  commission: 0.005  # 50 bps (5× higher)
  slippage: 0.002    # 20 bps (4× higher)
```

**Purpose**: Test agent's ability to learn cost-aware trading strategies

**Expected Behavior**:
- **Lower turnover** (2-5% vs 5-10% baseline)
- **More stable allocations** (fewer rebalances)
- **Longer holding periods**
- **Better net-of-costs efficiency**

**Expected Results**:
- **Sharpe Ratio**: 0.5-0.8 (vs 0.6-1.0)
- **Max Drawdown**: ~10% (similar to baseline)
- **Turnover**: 2-5% ← **KEY: 50% reduction**
- **Concentration**: 0.20-0.30

**Key Insight**: *The agent automatically reduces trading frequency when costs are high, demonstrating cost-awareness without explicit programming.*

**Comparison**:
```
Metric               Baseline    High Cost    Change
-------------------------------------------------------
Turnover             7%          3%           -57%
Sharpe               0.8         0.6          -25%
Max Drawdown         -12%        -10%         Better
Trading Costs        Lower       Higher       5× fees
Net Efficiency       Good        Better       Adapted
```

**Run Command**:
```bash
python scripts/run_experiment.py --config configs/high_transaction_cost.yaml
```

---

### Tight Risk Constraints

**Config**: [`tight_risk_constraints.yaml`](../configs/tight_risk_constraints.yaml)

**Modification from Baseline**:
```yaml
environment:
  max_position_per_asset: 0.2      # 20% vs 30%
  volatility_penalty: 1.0          # 2× baseline
  drawdown_penalty: 20.0           # 2× baseline
  concentration_penalty: 0.4       # 2× baseline
```

**Purpose**: Test risk management and diversification capabilities

**Expected Behavior**:
- **Better diversification** (lower HHI)
- **Smaller position sizes**
- **Lower portfolio volatility**
- **Shallower drawdowns**
- **More balanced weight distribution**

**Expected Results**:
- **Sharpe Ratio**: 0.5-0.7 (lower but safer)
- **Max Drawdown**: 5-10% ← **33% improvement**
- **Volatility**: 12-15% ← **Lower than baseline**
- **HHI**: 0.20-0.25 ← **More diversified**
- **Active Positions**: 4.5-5.0 (using all assets)

**Key Insight**: *The agent learns conservative, diversified strategies when penalized for concentration and volatility.*

**Comparison**:
```
Metric               Baseline    Tight Risk   Change
-------------------------------------------------------
Max Drawdown         -12%        -8%          -33%
Volatility           18%         14%          -22%
HHI (Concentration)  0.27        0.22         More balanced
Sharpe               0.8         0.6          Lower but safer
Risk-Adjusted        Good        Better       Conservative
```

**Run Command**:
```bash
python scripts/run_experiment.py --config configs/tight_risk_constraints.yaml
```

---

### Single Asset (SPY)

**Config**: [`single_asset_spy.yaml`](../configs/single_asset_spy.yaml)

**Modification from Baseline**:
```yaml
environment:
  n_assets: 1

data:
  symbols: ["SPY"]
```

**Purpose**: 
- Baseline comparison (active management vs buy-and-hold)
- Test simpler action space (1D vs 5D)
- Demonstrate system flexibility

**Expected Behavior**:
- **Binary-like actions** (in market vs out)
- **Simpler learning** (lower-dimensional action space)
- **No diversification benefit**
- **Market timing attempts**

**Expected Results**:
- **Sharpe Ratio**: 0.3-0.6 (vs SPY buy-hold ~0.4)
- **Max Drawdown**: 12-18% (higher, no diversification)
- **Volatility**: 18-22% (similar to SPY)
- **Turnover**: 10-20% (more active)

**Key Insight**: *The system works for both single and multi-asset scenarios. Single-asset is inherently riskier due to lack of diversification benefits.*

**Comparison**:
```
Strategy             Sharpe    Max DD    Volatility
-----------------------------------------------------
Buy & Hold SPY       0.40      -18%      20%
SAC Single Asset     0.45      -15%      19%
SAC Multi-Asset      0.80      -12%      16%  ← Best
```

**Run Command**:
```bash
python scripts/run_experiment.py --config configs/single_asset_spy.yaml
```

---

## How to Use This Gallery

### 1. Run an Experiment

```bash
# Choose an experiment config
python scripts/run_experiment.py --config configs/baseline_5asset.yaml

# Wait for training to complete (~30-60 minutes)
# Results automatically saved to runs/baseline_5asset/
```

### 2. Evaluate the Model

```bash
# Run evaluation on test data
python scripts/evaluate_model.py \
  --model runs/baseline_5asset/final_model.zip \
  --config configs/baseline_5asset.yaml \
  --output evaluation/baseline_5asset

# Generates metrics and plots
```

### 3. Review Results

```
runs/baseline_5asset/
├── evaluation/
│   ├── metrics.json          # 13 performance metrics
│   ├── summary.md            # Human-readable report
│   └── plots/                # 5 visualization plots
│       ├── equity_curve.png
│       ├── drawdown.png
│       ├── weight_heatmap.png
│       ├── turnover.png
│       └── rolling_metrics.png
│
└── diagnostics/
    ├── training_metrics.csv  # Training diagnostics
    ├── warnings.log          # Stability warnings
    └── plots/                # 4 diagnostic plots
        ├── losses.png
        ├── alpha.png
        ├── entropy.png
        └── q_values.png
```

### 4. Compare Across Experiments

```python
import json

# Load metrics from multiple experiments
with open('evaluation/baseline_5asset/metrics.json') as f:
    baseline = json.load(f)

with open('evaluation/high_transaction_cost/metrics.json') as f:
    high_cost = json.load(f)

# Compare key metrics
print(f"Baseline Sharpe: {baseline['risk_adjusted']['sharpe_ratio']:.2f}")
print(f"High Cost Sharpe: {high_cost['risk_adjusted']['sharpe_ratio']:.2f}")

print(f"\nBaseline Turnover: {baseline['trading']['average_turnover']:.3f}")
print(f"High Cost Turnover: {high_cost['trading']['average_turnover']:.3f}")
```

---

## Creating Custom Experiments

### Step 1: Copy Template

```bash
cp configs/baseline_5asset.yaml configs/my_experiment.yaml
```

### Step 2: Modify Parameters

```yaml
experiment:
  name: "my_experiment"
  description: "Testing custom hypothesis"

environment:
  # Modify constraints, costs, or penalties
  max_position_per_asset: 0.25
  commission: 0.002
  
data:
  # Change assets or time period
  symbols: ["SPY", "EFA", "DBC", "TLT", "VNQ"]
```

### Step 3: Run & Evaluate

```bash
# Train
python scripts/run_experiment.py --config configs/my_experiment.yaml

# Evaluate
python scripts/evaluate_model.py \
  --model runs/my_experiment/final_model.zip \
  --config configs/my_experiment.yaml \
  --output evaluation/my_experiment
```

---

## Interpretation Guidelines

### Good vs Poor Performance

| Metric | Excellent | Good | Fair | Poor |
|--------|-----------|------|------|------|
| **Sharpe Ratio** | > 1.5 | 1.0-1.5 | 0.5-1.0 | < 0.5 |
| **Max Drawdown** | > -5% | -5% to -10% | -10% to -20% | < -20% |
| **Turnover** | < 5% | 5-10% | 10-25% | > 25% |
| **HHI** (5 assets) | < 0.22 | 0.22-0.28 | 0.28-0.35 | > 0.35 |

### What to Look For

**Signs of Good Learning**:
- ✅ Stable or increasing equity curve
- ✅ Controlled drawdowns (< 15%)
- ✅ Reasonable turnover (< 15%)
- ✅ Diversified positions (HHI < 0.3 for multi-asset)
- ✅ Positive Sharpe ratio (> 0.5)

**Warning Signs**:
- ⚠️ Erratic equity curve
- ⚠️ Severe drawdowns (> 25%)
- ⚠️ Excessive trading (turnover > 30%)
- ⚠️ Concentrated positions (HHI > 0.5)
- ⚠️ Negative or very low Sharpe

---

## Contribution Guidelines

To add an experiment to the gallery:

1. **Create focused config** with clear hypothesis
2. **Run full training + evaluation**
3. **Document expected behavior and results**
4. **Add entry to this README**
5. **(Optional) Commit results for reproducibility**

---

## Technical Notes

- **Reproducibility**: All experiments use `seed: 42` by default
- **Training Time**: ~30-60 minutes per experiment on CPU, ~5-10 minutes on GPU
- **Data**: Historical data from yfinance (may update)
- **Evaluation**: Deterministic mode on test split (last 15% of data)

---

## Results Archive

Full experiment results (trained models, plots, metrics) stored in `runs/` directory after training.

For questions or issues, see main [README](../README.md).

---

**Gallery maintained to showcase system capabilities across diverse scenarios.**
