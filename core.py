"""Random datasets for PyTorch.

This module provides small utility datasets that generate random data on-the-fly
for quick experimentation and testing.
"""

from typing import Callable, Optional

import torch
from torch import Tensor
from torch.utils.data import Dataset

__all__ = [
    "RandomRegressionDataset",
    "RandomImageDataset",
]


class RandomRegressionDataset(Dataset):
    """Random regression dataset that generates samples on-the-fly.

    Each item is a tuple ``(x, y)`` with shapes ``(input_size,)`` and
    ``(output_size,)`` respectively. Values are sampled from a standard normal
    distribution using ``torch.randn``.

    Determinism: If ``seed`` is provided, samples are deterministic per index.

    Example:
        >>> from random_dataset import RandomRegressionDataset
        >>> ds = RandomRegressionDataset(num_samples=1000, input_size=16, output_size=3, seed=42)
        >>> x, y = ds[0]
        >>> x.shape, y.shape
        (torch.Size([16]), torch.Size([3]))
    """

    def __init__(
        self,
        num_samples: int,
        input_size: int,
        output_size: int,
        seed: Optional[int] = None,
        dtype: torch.dtype = torch.float32,
    ) -> None:
        if num_samples < 0:
            raise ValueError("num_samples must be non-negative")
        if input_size <= 0:
            raise ValueError("input_size must be positive")
        if output_size <= 0:
            raise ValueError("output_size must be positive")

        self.num_samples = int(num_samples)
        self.input_size = int(input_size)
        self.output_size = int(output_size)
        self.seed = int(seed) if seed is not None else None
        self.dtype = dtype

    def __len__(self) -> int:
        return self.num_samples

    def _make_generator(self, index: int) -> Optional[torch.Generator]:
        if self.seed is None:
            return None
        # Mix the base seed with the index to achieve deterministic per-index sampling.
        # Use a 64-bit wrap-around to stay in the valid range for manual_seed.
        mixed = (self.seed ^ (index * 0x9E3779B97F4A7C15)) & 0xFFFFFFFFFFFFFFFF
        g = torch.Generator()
        g.manual_seed(mixed)
        return g

    def __getitem__(self, index: int) -> tuple[Tensor, Tensor]:
        if index < 0 or index >= self.num_samples:
            raise IndexError("index out of range")
        gen = self._make_generator(index)
        x = torch.randn(self.input_size, dtype=self.dtype, generator=gen)
        y = torch.randn(self.output_size, dtype=self.dtype, generator=gen)
        return x, y


class RandomImageDataset(Dataset):
    """Random grayscale image classification dataset.

    Each item is a tuple ``(image, label)`` where ``image`` has shape
    ``(1, image_size, image_size)`` with values in ``[0, 1]`` sampled via
    ``torch.rand`` and ``label`` is an integer tensor in
    ``[0, num_classes - 1]``.

    Determinism: If ``seed`` is provided, samples are deterministic per index.

    Example:
        >>> from random_dataset import RandomImageDataset
        >>> ds = RandomImageDataset(num_samples=500, image_size=28, num_classes=10, seed=123)
        >>> image, label = ds[0]
        >>> image.shape, int(label)
        (torch.Size([1, 28, 28]), 7)
    """

    def __init__(
        self,
        num_samples: int,
        image_size: int,
        num_classes: int,
        seed: Optional[int] = None,
        dtype: torch.dtype = torch.float32,
        transform: Optional[Callable[[Tensor], Tensor]] = None,
    ) -> None:
        if num_samples < 0:
            raise ValueError("num_samples must be non-negative")
        if image_size <= 0:
            raise ValueError("image_size must be positive")
        if num_classes <= 0:
            raise ValueError("num_classes must be positive")

        self.num_samples = int(num_samples)
        self.image_size = int(image_size)
        self.num_classes = int(num_classes)
        self.seed = int(seed) if seed is not None else None
        self.dtype = dtype
        self.transform = transform

    def __len__(self) -> int:
        return self.num_samples

    def _make_generator(self, index: int) -> Optional[torch.Generator]:
        if self.seed is None:
            return None
        mixed = (self.seed ^ (index * 0x9E3779B97F4A7C15)) & 0xFFFFFFFFFFFFFFFF
        g = torch.Generator()
        g.manual_seed(mixed)
        return g

    def __getitem__(self, index: int) -> tuple[Tensor, Tensor]:
        if index < 0 or index >= self.num_samples:
            raise IndexError("index out of range")
        gen = self._make_generator(index)
        image = torch.rand(
            (1, self.image_size, self.image_size),
            dtype=self.dtype,
            generator=gen,
        )
        label = torch.randint(
            low=0,
            high=self.num_classes,
            size=(),
            generator=gen,
            dtype=torch.int64,
        )
        if self.transform is not None:
            image = self.transform(image)
        return image, label


