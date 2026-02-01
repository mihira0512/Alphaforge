"""Utility functions for reproducibility."""

import random
import numpy as np


def set_global_seeds(seed: int):
    """
    Set seeds for all random sources.
    
    Args:
        seed: Random seed
    """
    random.seed(seed)
    np.random.seed(seed)
    
    try:
        import torch
        torch.manual_seed(seed)
        
        if torch.cuda.is_available():
            torch.cuda.manual_seed(seed)
            torch.cuda.manual_seed_all(seed)
            torch.backends.cudnn.deterministic = True
            torch.backends.cudnn.benchmark = False
    except ImportError:
        pass  # PyTorch not installed
