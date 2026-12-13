"""GPU versions of model auto-detection and ``ParameterGuesser``.

Input layout is the flat fitting layout ``(n_pol, n_frange, n_pixel, n_freq)`` (float64).
Per-pixel estimators follow the numba kernels in :mod:`qdmpy.fitting.guess` step by step;
only the 4 median spectra used for peak counting leave the GPU.
"""

from __future__ import annotations

from collections import Counter

import numpy as np
import torch
from loguru import logger
from scipy.signal import find_peaks

from qdmpy.constants import AHYP_14N, AHYP_15N
from qdmpy.exceptions import ParameterError
from qdmpy.fitting.guess import (
    _DETECTION_CONFIDENCE_THRESHOLD,
    _relative_prominence,
    get_model_by_peaks,
)
from qdmpy.fitting.guesser import (
    _MIN_WIDTH_GHZ,
    _RESIDUAL_WARN_THRESHOLD,
    _WIDTH_AHYP_CORRECTION_14N,
    _WIDTH_AHYP_CORRECTION_15N,
)
from qdmpy.fitting.models import Model
from qdmpy.gpu.ops import div
from qdmpy.gpu.stats import median, nanmedian


def guess_model(flat: torch.Tensor, median_spectra: torch.Tensor | None = None) -> Model:
    """``qdmpy.fitting.guess.guess_model`` with the pixel median taken on the GPU.

    Args:
        flat: ``(n_pol, n_frange, n_pixel, n_freq)`` spectra.
        median_spectra: ``nanmedian(flat, dim=2)`` if already computed.
    """
    logger.info("Trying to detect best fitting model for ODMR data.")
    if median_spectra is None:
        median_spectra = nanmedian(flat, dim=2)
    spectra = median_spectra.cpu().numpy()  # (n_pol, n_frange, n_freq)
    counts = []
    for p, f in np.ndindex(*spectra.shape[:2]):
        spectrum = spectra[p, f]
        counts.append(len(find_peaks(-spectrum, prominence=_relative_prominence(spectrum))[0]))
    n_peaks, votes = Counter(counts).most_common(1)[0]
    model = get_model_by_peaks(n_peaks)
    if votes / len(counts) < _DETECTION_CONFIDENCE_THRESHOLD:
        logger.warning(
            "Low-confidence model detection: using {} ({} peaks) as best guess.",
            model.name,
            n_peaks,
        )
    else:
        logger.info("Detected model: {}", model.name)
    return model


def _edge_sums(x: torch.Tensor, n_edge: int) -> tuple[torch.Tensor, torch.Tensor]:
    return x[..., :n_edge].sum(dim=-1), x[..., -n_edge:].sum(dim=-1)


def absorption_centroid(x: torch.Tensor, freq: torch.Tensor) -> torch.Tensor:
    """Absorption-weighted centroid; frequency midpoint when nothing dips below baseline."""
    n_edge = max(1, x.shape[-1] // 10)
    left, right = _edge_sums(x, n_edge)
    baseline = div(left + right, 2.0 * n_edge)
    a = baseline.unsqueeze(-1) - x
    absorption = torch.where(a > 0.0, a, 0.0)  # NaN samples compare False and drop out
    weight = absorption.sum(dim=-1)
    centroid = (absorption * freq).sum(dim=-1) / weight
    midpoint = (freq[0] + freq[-1]) / 2.0
    return torch.where(weight > 0.0, centroid, midpoint)


def top3_contrast(x: torch.Tensor) -> torch.Tensor:
    """|(mean of 3 largest - mean of 3 smallest) / mean of 3 largest|, NaN skipped.

    Each short spectrum is sorted once (faster than two ``topk`` calls); the sums keep
    ``topk``'s order: largest first, smallest first.
    """
    nan = torch.isnan(x)
    ascending = torch.sort(torch.where(nan, float("-inf"), x), dim=-1).values
    mx = div(ascending[..., -1] + ascending[..., -2] + ascending[..., -3], 3.0)
    if bool(nan.any()):
        ascending = torch.sort(torch.where(nan, float("inf"), x), dim=-1).values
    mn = div(ascending[..., 0] + ascending[..., 1] + ascending[..., 2], 3.0)
    return torch.where(mx == 0.0, 0.0, torch.abs((mx - mn) / mx))


def _far_edge_baseline(x: torch.Tensor, min_idx: torch.Tensor) -> torch.Tensor:
    """Mean of the edge farther from the dip; the other edge if that one is all NaN."""
    n_freq = x.shape[-1]
    n_edge = max(1, n_freq // 10)
    finite = ~torch.isnan(x)
    zeroed = torch.where(finite, x, 0.0)
    left_n, right_n = finite[..., :n_edge].sum(-1), finite[..., -n_edge:].sum(-1)
    left = zeroed[..., :n_edge].sum(-1) / left_n
    right = zeroed[..., -n_edge:].sum(-1) / right_n
    prefer_right = min_idx < n_freq // 2
    first = torch.where(prefer_right, right, left)
    first_ok = torch.where(prefer_right, right_n > 0, left_n > 0)
    other = torch.where(right_n > 0, right, left)
    other_ok = (right_n > 0) | (left_n > 0)
    return torch.where(first_ok, first, torch.where(other_ok, other, float("nan")))


def halfpower_width(x: torch.Tensor, freq: torch.Tensor) -> torch.Tensor:
    """Envelope HWHM from the half-depth crossings either side of the deepest sample."""
    n_freq = x.shape[-1]
    nan = torch.isnan(x)
    masked = torch.where(nan, float("inf"), x)
    min_val, min_idx = masked.min(dim=-1)  # first occurrence of the minimum
    has_min = ~nan.all(dim=-1)
    baseline = _far_edge_baseline(x, min_idx)
    half_depth = (baseline + min_val) / 2.0

    idx = torch.arange(n_freq, device=x.device)
    above = (~nan) & (x >= half_depth.unsqueeze(-1))
    before = above & (idx < min_idx.unsqueeze(-1))
    after = above & (idx > min_idx.unsqueeze(-1))
    left_idx = torch.where(before, idx, -1).max(dim=-1).values.clamp(min=0)
    right_idx = torch.where(after, idx, n_freq).min(dim=-1).values.clamp(max=n_freq - 1)
    hwhm = torch.abs(freq[right_idx] - freq[left_idx]) / 2.0
    ok = has_min & ~torch.isnan(baseline)
    return torch.where(ok, hwhm, 0.0)


def _width_guess(model: Model, envelope_hwhm: torch.Tensor) -> torch.Tensor:
    if model.n_peaks == 3:
        return torch.clamp(
            envelope_hwhm - _WIDTH_AHYP_CORRECTION_14N * AHYP_14N, min=_MIN_WIDTH_GHZ
        )
    if model.n_peaks == 2:
        return torch.clamp(
            envelope_hwhm - _WIDTH_AHYP_CORRECTION_15N * AHYP_15N, min=_MIN_WIDTH_GHZ
        )
    return envelope_hwhm


def _offset_guess(x: torch.Tensor) -> torch.Tensor:
    n_edge = max(1, x.shape[-1] // 10)
    left, right = _edge_sums(x, n_edge)
    return (div(left, n_edge) + div(right, n_edge)) / 2.0 - 1.0


def guess_parameters(
    model: Model,
    x: torch.Tensor,
    freq: torch.Tensor,
    median_spectra: torch.Tensor | None = None,
) -> torch.Tensor:
    """``ParameterGuesser.guess`` for one frequency range.

    Args:
        model: Resolved model.
        x: Spectra, shape (n_pol, n_pixel, n_freq), float64.
        freq: Frequency axis of this range in GHz, shape (n_freq,), float64.
        median_spectra: ``median(x, dim=1)`` if already computed (for the residual check).

    Returns:
        Initial parameters, shape (n_pol, n_pixel, n_params), float32.
    """
    estimators = {
        "center": lambda: absorption_centroid(x, freq),
        "contrast": lambda: top3_contrast(x),
        "width": lambda: _width_guess(model, halfpower_width(x, freq)),
        "offset": lambda: _offset_guess(x),
    }
    cache: dict[str, torch.Tensor] = {}
    columns = []
    for name in model.parameter_names:
        kind = model.parameter_types[name]
        if kind not in estimators:
            msg = f"Unknown parameter type: {kind}"
            raise ParameterError(msg)
        logger.debug("Guessing {} parameters", kind)
        if kind not in cache:
            cache[kind] = estimators[kind]()
        columns.append(cache[kind].to(torch.float32))
    params = torch.stack(columns, dim=-1)
    if median_spectra is None:
        median_spectra = median(x, dim=1)
    _log_median_residual(model, median_spectra, params, freq)
    return params


def _log_median_residual(
    model: Model, median_spectra: torch.Tensor, params: torch.Tensor, freq: torch.Tensor
) -> None:
    """Same check as ``ParameterGuesser._log_median_residual`` (medians taken on the GPU)."""
    median_data = median_spectra.cpu().numpy()  # (n_pol, n_freq)
    median_params = median(params, dim=1).cpu().numpy()  # (n_pol, n_params) float32
    f = freq.cpu().numpy()
    for p in range(median_data.shape[0]):
        predicted = model.func(f, median_params[p])
        msr = float(np.mean((median_data[p] - predicted) ** 2))
        if msr > _RESIDUAL_WARN_THRESHOLD:
            logger.warning(
                "Poor initial guess (pol={}): median MSR={:.4f} exceeds threshold {:.4f}.",
                p,
                msr,
                _RESIDUAL_WARN_THRESHOLD,
            )
        else:
            logger.debug("Median guess residual (pol={}): MSR={:.4f}", p, msr)
