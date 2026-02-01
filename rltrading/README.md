# RL Trading - Clean Project Structure

Minimal RL trading framework with clean separation of concerns.

## Structure

```
rltrading/
├── env/              # Trading environments
│   └── trading_env.py
├── agents/           # RL agent implementations
│   └── base_agent.py
├── training/         # Training orchestration
│   └── trainer.py
├── evaluation/       # Performance evaluation
│   └── evaluator.py
└── configs/          # Configuration files
    └── default.yaml
```

## Quick Start

```python
from rltrading.env import TradingEnv
from rltrading.training import Trainer

# Create environment
env = TradingEnv(data)

# Create agent (implement your own)
agent = YourAgent(env)

# Train
trainer = Trainer(agent, env)
trainer.train(total_timesteps=100000)

# Evaluate
results = trainer.evaluate(n_episodes=10)
```

## Installation

```bash
pip install -e .
```
