"""B111 maps and the Fourier Bx/By/Bz reconstruction on the GPU.

Mirrors ``FitResult._compute_b111`` and ``qdmpy.magnetic_map._reconstruct_bxyz``.
"""

from __future__ import annotations

import math

import torch
from loguru import logger

from qdmpy.constants import GAMMA_NV
from qdmpy.gpu.ops import div
from qdmpy.magnetic_map import _DEFAULT_PAD_FRACTION


def b111_maps(center: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """(remanent, induced) B111 in uT from centers of shape (2, 2, H, W) in GHz.

    The library computes the splitting in the centers' float32, then applies the
    per-polarity sign with an int64 array, which promotes the rest to float64.
    """
    logger.info("Computing B111 magnetic field components")
    split = div(div(center[:, 1] - center[:, 0], 2.0), GAMMA_NV) * 1e6
    sign = torch.tensor([-1.0, 1.0], dtype=torch.float64, device=center.device).view(2, 1, 1)
    delta = split.to(torch.float64) * sign
    neg_diff, pos_diff = delta[0], delta[1]
    return (neg_diff + pos_diff) / 2, (neg_diff - pos_diff) / 2


def reconstruct_bxyz(
    b111: torch.Tensor,
    pixel_spacing: float,
    nv_axis: tuple[float, float, float],
    epsilon: float,
    pad_fraction: float = _DEFAULT_PAD_FRACTION,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """(Bx, By, Bz) from a float64 B111 map: mean removed, zero-padded, Fourier-inverted."""
    logger.info("Reconstructing 3D magnetic field from B111 map")
    ny, nx = b111.shape
    pad_y, pad_x = round(pad_fraction * ny), round(pad_fraction * nx)
    padded = torch.nn.functional.pad(b111 - b111.mean(), (pad_x, pad_x, pad_y, pad_y))
    big_y, big_x = padded.shape
    kw = {"dtype": torch.float64, "device": b111.device}
    ky = 2 * math.pi * torch.fft.fftfreq(big_y, d=pixel_spacing, **kw).view(-1, 1)
    kx = 2 * math.pi * torch.fft.fftfreq(big_x, d=pixel_spacing, **kw).view(1, -1)
    k = torch.sqrt(kx**2 + ky**2)
    ux, uy, uz = nv_axis
    denom = uz * k - uy * 1j * ky - ux * 1j * kx + epsilon
    f_bz = torch.fft.fft2(padded) * (k / denom)
    k_safe = k + epsilon
    crop = (slice(pad_y, pad_y + ny), slice(pad_x, pad_x + nx))
    bz = torch.fft.ifft2(f_bz).real[crop]
    bx = torch.fft.ifft2(f_bz * (-1j * kx / k_safe)).real[crop]
    by = torch.fft.ifft2(f_bz * (-1j * ky / k_safe)).real[crop]
    return bx, by, bz
