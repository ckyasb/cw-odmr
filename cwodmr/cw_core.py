"""Contrast spectra as defined in "CW谱线计算方法.docx".

contrast(point k, after L loops) = sum_{l<=L} signal_l[k] / sum_{l<=L} reference_l[k]

* whole image : signal/reference = mean grey value of the whole 96x96 frame
  (ratio of means == ratio of sums, the reference PNG y-label says
  "Sum(Signal) / Sum(Reference)").
* per pixel   : the same, independently for each of the 96x96 pixels.
Accumulation is done in float64 (exact for integer sums < 2**53).
"""
from __future__ import annotations

import numpy as np


def frequencies(start_mhz: float = 2800.0, stop_mhz: float = 2940.0, n_points: int = 50) -> np.ndarray:
    return np.linspace(start_mhz, stop_mhz, n_points)


def split_signal_reference(frames: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """frames (L, 2N, H, W) -> signal (L, N, H, W), reference (L, N, H, W)."""
    return frames[:, 0::2], frames[:, 1::2]


def cumulative_whole_image(frames: np.ndarray) -> np.ndarray:
    """(L, N) contrast of the whole image after 1..L loops."""
    sig, ref = split_signal_reference(frames)
    s = np.cumsum(sig.sum(axis=(2, 3), dtype=np.float64), axis=0)
    r = np.cumsum(ref.sum(axis=(2, 3), dtype=np.float64), axis=0)
    return s / r


def cumulative_per_pixel(frames: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Per-pixel cumulative sums and contrast.

    Returns (sig_cum, ref_cum, contrast), each (L, N, H, W) float64.
    Pixels whose reference sum is 0 get NaN contrast.
    """
    sig, ref = split_signal_reference(frames)
    s = np.cumsum(sig.astype(np.float64), axis=0)
    r = np.cumsum(ref.astype(np.float64), axis=0)
    with np.errstate(divide="ignore", invalid="ignore"):
        c = np.where(r > 0, s / r, np.nan)
    return s, r, c
