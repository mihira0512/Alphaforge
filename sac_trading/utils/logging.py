"""Logging utilities for experiments."""

import pandas as pd
from pathlib import Path
from typing import Optional


class ExperimentLogger:
    """Lightweight experiment logger with TensorBoard and CSV support."""
    
    def __init__(
        self,
        log_dir: str,
        use_tensorboard: bool = True,
        use_csv: bool = True
    ):
        self.log_dir = Path(log_dir)
        self.log_dir.mkdir(parents=True, exist_ok=True)
        
        # TensorBoard
        self.tb_writer = None
        if use_tensorboard:
            try:
                from torch.utils.tensorboard import SummaryWriter
                self.tb_writer = SummaryWriter(str(self.log_dir))
            except ImportError:
                print("Warning: TensorBoard not available")
        
        # CSV
        self.csv_path = None
        self.csv_buffer = []
        if use_csv:
            self.csv_path = self.log_dir / "metrics.csv"
    
    def log_scalar(self, key: str, value: float, step: int):
        """Log a scalar value."""
        if self.tb_writer:
            self.tb_writer.add_scalar(key, value, step)
        
        if self.csv_path:
            self.csv_buffer.append({
                'step': step,
                'key': key,
                'value': value
            })
    
    def log_dict(self, dict_values: dict, step: int):
        """Log multiple scalars at once."""
        for key, value in dict_values.items():
            self.log_scalar(key, value, step)
    
    def flush(self):
        """Flush buffers to disk."""
        if self.tb_writer:
            self.tb_writer.flush()
        
        if self.csv_path and self.csv_buffer:
            df = pd.DataFrame(self.csv_buffer)
            
            # Append or create
            if self.csv_path.exists():
                df.to_csv(self.csv_path, mode='a', header=False, index=False)
            else:
                df.to_csv(self.csv_path, index=False)
            
            self.csv_buffer = []
    
    def close(self):
        """Close logger and flush remaining data."""
        self.flush()
        
        if self.tb_writer:
            self.tb_writer.close()
