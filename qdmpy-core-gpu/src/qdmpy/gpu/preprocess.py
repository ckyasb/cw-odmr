"""GPU versions of the default ODMR processors (binning, mean normalisation, fluorescence).

Each function mirrors one processor in :mod:`qdmpy.odmr.processors` on a
``(n_pol, n_frange, y, x, n_freq)`` float64 CUDA tensor. xarray reductions skip NaN,
so the NaN-skipping torch reductions are used throughout.
"""

from __future__ import annotations

import torch
from loguru import logger

from qdmpy.constants import FLUORESCENCE_DELTA_THRESHOLD
from qdmpy.exceptions import DataShapeError


def bin_spatial(data: torch.Tensor, bin_factor: int) -> torch.Tensor:
    """``BinningProcessor``: ``coarsen(y=b, x=b, boundary='trim').mean()``."""
    if bin_factor == 1:
        logger.debug("Bin factor is 1, skipping binning")
        return data
    n_pol, n_frange, n_y, n_x, n_freq = data.shape
    if bin_factor > min(n_y, n_x):
        msg = f"bin_factor={bin_factor} exceeds the scan dimensions ({n_y}, {n_x})"
        raise DataShapeError(msg)
    ny, nx = n_y // bin_factor, n_x // bin_factor
    trimmed = data[:, :, : ny * bin_factor, : nx * bin_factor]
    blocks = trimmed.reshape(n_pol, n_frange, ny, bin_factor, nx, bin_factor, n_freq)
    logger.debug("Binning data with factor: {}", bin_factor)
    return blocks.nanmean(dim=(3, 5))


def normalize_mean(data: torch.Tensor) -> torch.Tensor:
    """``NormalizationProcessor(method='mean')``: divide each spectrum by its mean."""
    factors = data.nanmean(dim=-1, keepdim=True)
    zero = factors == 0
    n_zero = int(zero.sum())
    if n_zero:
        logger.warning(
            "NormalizationProcessor: {} pixel(s) have a zero mean factor and will be NaN", n_zero
        )
    return data / torch.where(zero, torch.full_like(factors, float("nan")), factors)


def _representative_pixel(flat: torch.Tensor, pixel_mean: torch.Tensor) -> int:
    """Pixel ``analyze_fluorescence_effects`` reports: largest delta under the threshold."""
    delta = torch.nansum((flat - pixel_mean) ** 2, dim=-1)  # (n_pol, n_frange, n_pixel)
    delta = torch.where(delta > FLUORESCENCE_DELTA_THRESHOLD, float("nan"), delta)
    finite = ~torch.isnan(delta)
    n_pixels = flat.shape[2]
    if not bool(finite.any()):
        logger.warning("All values in delta_copy are NaN. Using middle pixel.")
        return n_pixels // 2
    flat_max = torch.where(finite, delta, float("-inf")).reshape(-1).argmax()
    return int(flat_max) % n_pixels


def fluorescence_correction(data: torch.Tensor, correction_factor: float) -> torch.Tensor:
    """``FluorescenceCorrectionProcessor``: subtract a share of the global mean spectrum."""
    logger.info("Applying fluorescence correction with factor: {}", correction_factor)
    n_pol, n_frange, n_y, n_x, n_freq = data.shape
    flat = data.reshape(n_pol, n_frange, n_y * n_x, n_freq)
    mean_data = flat.nanmean(dim=2, keepdim=True)  # (n_pol, n_frange, 1, n_freq)
    logger.info("Automatically selected pixel index: {}", _representative_pixel(flat, mean_data))

    n_edge = max(int(n_freq * 0.05), 1)
    baseline_left = mean_data[..., :n_edge].nanmean(dim=-1, keepdim=True)
    baseline_right = mean_data[..., -n_edge:].nanmean(dim=-1, keepdim=True)
    baseline_corrected = mean_data - (baseline_left + baseline_right) / 2
    correction = (correction_factor * baseline_corrected).reshape(n_pol, n_frange, 1, 1, n_freq)
    return data - correction


def preprocess(
    data: torch.Tensor,
    *,
    bin_factor: int,
    normalize: bool,
    fluorescence_correction_factor: float | None,
) -> torch.Tensor:
    """Run the processor chain ``load_measurement_folder_data`` builds, in its order."""
    logger.info("Starting processing pipeline.")
    data = bin_spatial(data, bin_factor)
    if normalize:
        data = normalize_mean(data)
    if fluorescence_correction_factor is not None:
        data = fluorescence_correction(data, fluorescence_correction_factor)
    logger.info("Processing pipeline completed.")
    return data
