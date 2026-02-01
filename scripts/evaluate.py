"""Evaluation script - CLI interface."""

import argparse
import numpy as np
from rltrading.env import TradingEnv, TradingEnvConfig
from rltrading.agents import PPOAgent
from rltrading.data import load_market_data, split_data
from rltrading.evaluation.metrics import MetricsCalculator
from rltrading.evaluation.visualizer import MetricsVisualizer
from rltrading.evaluation.reporter import ReportGenerator


def main():
    parser = argparse.ArgumentParser(description="Evaluate RL trading agent")
    parser.add_argument("--model", type=str, required=True, help="Model path")
    parser.add_argument("--data-start", type=str, default="2023-01-01", help="Start date")
    parser.add_argument("--data-end", type=str, default="2023-12-31", help="End date")
    parser.add_argument("--n-episodes", type=int, default=1, help="Number of episodes")
   parser.add_argument("--output-dir", type=str, default="./eval_results", help="Output directory")
    
    args = parser.parse_args()
    
    print(f"{'='*60}")
    print(f"Evaluating Model: {args.model}")
    print(f"{'='*60}\n")
    
    # 1. Load  data
    print("1. Loading test data...")
    data = load_market_data(
        symbols=['SPY'],
        start_date=args.data_start,
        end_date=args.data_end
    )
    
    # 2. Create environment
    env = TradingEnv(data, TradingEnvConfig(), mode="test")
    
    # 3. Load agent
    print("2. Loading model...")
    agent = PPOAgent(env)
    agent.load(args.model)
    
    # 4. Run evaluation
    print("3. Running evaluation...")
    portfolio_values = []
    
    for ep in range(args.n_episodes):
        obs, _ = env.reset()
        done = False
        
        while not done:
            action, _ = agent.predict(obs, deterministic=True)
            obs, reward, terminated, truncated, info = env.step(action)
            portfolio_values.append(info['portfolio_value'])
            done = terminated or truncated
    
    # 5. Calculate metrics
    print("4. Calculating metrics...")
    calc = MetricsCalculator()
    metrics = calc.calculate_all(np.array(portfolio_values))
    
    print("\n" + metrics.summary())
    
    # 6. Generate report
    print("\n5. Generating report...")
    reporter = ReportGenerator()
    report_path = reporter.generate_html_report(
        portfolio_values=np.array(portfolio_values),
        experiment_name="Evaluation",
        output_dir=args.output_dir
    )
    
    print(f"\n✅ Evaluation complete! Report: {report_path}")


if __name__ == "__main__":
    main()
