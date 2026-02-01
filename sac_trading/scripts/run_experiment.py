"""Main entry point for running SAC trading experiments."""

import argparse
import sys
from pathlib import Path

# Add parent directory to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from sac_trading.training.experiment_runner import ExperimentRunner


def main():
    """Run experiment from config file."""
    
    parser = argparse.ArgumentParser(
        description="Run SAC trading experiment",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Run baseline experiment
  python run_experiment.py --config ../configs/baseline_5asset.yaml
  
  # Quick test
  python run_experiment.py --config ../configs/quick_test.yaml
        """
    )
    
    parser.add_argument(
        "--config",
        type=str,
        required=True,
        help="Path to experiment configuration YAML file"
    )
    
    args = parser.parse_args()
    
    # Banner
    print("\n" + "="*60)
    print("  ╔═══════════════════════════════════════════════════╗")
    print("  ║             ALPHAFORGE                            ║")
    print("  ║     AI-Powered Portfolio Management               ║")
    print("  ╚═══════════════════════════════════════════════════╝")
    print("="*60)
    
    # Check config exists
    config_path = Path(args.config)
    if not config_path.exists():
        print(f"\n❌ Error: Config file not found")
        print(f"   Path: {config_path}")
        print(f"   → Check the path and try again")
        sys.exit(1)
    
    print(f"\n🔧 Configuration")
    print(f"   └─ Config: {config_path.name}")
    
    # Run experiment
    try:
        print("\n🚀 Starting experiment...\n")
        runner = ExperimentRunner(str(config_path))
        runner.run()
        print("\n✓  Experiment completed successfully")
    except Exception as e:
        print(f"\n❌ Experiment failed")
        print(f"   Error: {type(e).__name__}")
        print(f"   Message: {e}")
        print(f"\n   → Check the error message above and config file")
        import traceback
        traceback.print_exc()
        sys.exit(1)


if __name__ == "__main__":
    main()
