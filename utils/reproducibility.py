"""
Reproducibility Utilities

Ensures deterministic execution across all random number generators.
Critical for academic research and experimental reproducibility.
"""

import os
import random
import numpy as np
import torch
from typing import Optional
import json
from pathlib import Path
from datetime import datetime


def set_global_seed(seed: int):
    """
    Set random seeds for all libraries to ensure reproducibility.
    
    Args:
        seed: Random seed value
        
    Note:
        This sets seeds for:
        - Python's random module
        - NumPy
        - PyTorch (CPU and CUDA)
        - Environment variables for deterministic operations
    """
    # Python random
    random.seed(seed)
    
    # NumPy
    np.random.seed(seed)
    
    # PyTorch
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)  # For multi-GPU
        
    # Make PyTorch operations deterministic (may reduce performance)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    
    # Set environment variables for additional determinism
    os.environ['PYTHONHASHSEED'] = str(seed)


def save_experiment_metadata(
    config_dict: dict,
    output_dir: str,
    experiment_name: str,
    include_timestamp: bool = True
):
    """
    Save complete experiment configuration and metadata for reproducibility.
    
    Args:
        config_dict: Dictionary of all configuration parameters
        output_dir: Directory to save metadata
        experiment_name: Name of the experiment
        include_timestamp: Whether to include timestamp in filename
    """
    Path(output_dir).mkdir(parents=True, exist_ok=True)
    
    # Add metadata
    metadata = {
        "experiment_name": experiment_name,
        "timestamp": datetime.now().isoformat(),
        "config": config_dict,
        "system_info": {
            "python_version": f"{torch.version.__version__}",
            "numpy_version": np.__version__,
            "torch_version": torch.__version__,
            "cuda_available": torch.cuda.is_available(),
        }
    }
    
    # Generate filename
    if include_timestamp:
        timestamp_str = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = f"{experiment_name}_{timestamp_str}.json"
    else:
        filename = f"{experiment_name}.json"
    
    filepath = Path(output_dir) / filename
    
    with open(filepath, 'w') as f:
        json.dump(metadata, f, indent=2, default=str)
    
    print(f"Experiment metadata saved to: {filepath}")
    return str(filepath)


def load_experiment_metadata(filepath: str) -> dict:
    """
    Load experiment metadata from JSON file.
    
    Args:
        filepath: Path to metadata JSON file
        
    Returns:
        Dictionary containing experiment configuration and metadata
    """
    with open(filepath, 'r') as f:
        metadata = json.load(f)
    return metadata


class ReproducibleExperiment:
    """
    Context manager for reproducible experiments.
    
    Ensures all random seeds are set and metadata is saved.
    
    Example:
        >>> with ReproducibleExperiment(seed=42, name="my_experiment") as exp:
        >>>     # All operations here are reproducible
        >>>     train_agent(...)
    """
    
    def __init__(
        self,
        seed: int,
        experiment_name: str,
        config_dict: Optional[dict] = None,
        output_dir: str = "./experiment_logs"
    ):
        self.seed = seed
        self.experiment_name = experiment_name
        self.config_dict = config_dict or {}
        self.output_dir = output_dir
        self.metadata_path = None
        
    def __enter__(self):
        """Set up reproducible environment."""
        set_global_seed(self.seed)
        
        if self.config_dict:
            self.metadata_path = save_experiment_metadata(
                config_dict=self.config_dict,
                output_dir=self.output_dir,
                experiment_name=self.experiment_name
            )
        
        return self
    
    def __exit__(self, exc_type, exc_val, exc_tb):
        """Cleanup."""
        if exc_type is not None:
            print(f"Experiment failed with error: {exc_val}")
        return False


def verify_reproducibility(seed: int, func, n_runs: int = 3) -> bool:
    """
    Verify that a function produces identical results across multiple runs.
    
    Useful for testing reproducibility of training or evaluation procedures.
    
    Args:
        seed: Random seed to use
        func: Function to test (should return a numeric value)
        n_runs: Number of runs to compare
        
    Returns:
        True if all runs produce identical results
    """
    results = []
    
    for _ in range(n_runs):
        set_global_seed(seed)
        result = func()
        results.append(result)
    
    # Check if all results are identical
    first_result = results[0]
    all_identical = all(
        np.allclose(r, first_result) if isinstance(r, (np.ndarray, float, int))
        else r == first_result
        for r in results
    )
    
    if not all_identical:
        print("WARNING: Results are not reproducible!")
        print(f"Results across {n_runs} runs:")
        for i, r in enumerate(results):
            print(f"  Run {i+1}: {r}")
    else:
        print(f"✓ Reproducibility verified across {n_runs} runs")
    
    return all_identical
