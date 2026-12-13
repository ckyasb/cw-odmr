"""Small tensor helpers shared by the GPU stages."""

from __future__ import annotations

import torch


def div(x: torch.Tensor, divisor: float) -> torch.Tensor:
    """Elementwise ``x / divisor`` rounded like NumPy.

    For a Python-scalar divisor PyTorch's CUDA kernel multiplies by the reciprocal, which
    can differ from a true division in the last bit. A 0-dim device tensor keeps it a
    true division.
    """
    return x / torch.tensor(divisor, dtype=x.dtype, device=x.device)
