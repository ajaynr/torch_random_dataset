"""random_dataset package: random datasets for quick PyTorch experiments.

Public API:
    from random_dataset import RandomRegressionDataset, RandomImageDataset
"""

from .core import RandomRegressionDataset, RandomImageDataset  # re-export

__all__ = [
    "RandomRegressionDataset",
    "RandomImageDataset",
]


