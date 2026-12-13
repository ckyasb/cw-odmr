"""Reductions on CUDA tensors that reproduce NumPy's semantics exactly.

``torch.median`` returns the lower of the two middle values for an even count and
``torch.quantile`` refuses tensors this large, so NumPy's median (mean of the two middle
values) is rebuilt from order statistics. ``torch.sort`` orders NaN after every number.

Long slices (the pixel axis of an ODMR stack) are not sorted. A random sample (fixed
seed) brackets the two middle order statistics of every slice; exact counts confirm the
bracket, and only the values inside it (a few percent) are sorted. If any bracket misses,
a full sort is used, so the result never depends on the sample.
"""

from __future__ import annotations

import math

import torch
from loguru import logger

_SELECT_MIN_LENGTH = 1 << 16
_SELECT_MIN_SIZE = 1 << 26  # below this, sorting is as fast
_SAMPLE_STRIDE = 64
_SAMPLE_SEED = 0
_MARGIN_SIGMAS = 6.0
_MAX_WINDOW_SHARE = 0.125


def _middle_mean(
    sorted_x: torch.Tensor, lo: torch.Tensor, hi: torch.Tensor, dim: int
) -> torch.Tensor:
    a = torch.gather(sorted_x, dim, lo.unsqueeze(dim)).squeeze(dim)
    b = torch.gather(sorted_x, dim, hi.unsqueeze(dim)).squeeze(dim)
    return (a + b) / 2


def _middle_ranks(count: torch.Tensor, length: int) -> tuple[torch.Tensor, torch.Tensor]:
    """0-based ranks of the two middle values among ``count`` non-NaN values."""
    lo = (count - 1).clamp(min=0) // 2
    hi = (count // 2).clamp(max=length - 1)
    return lo, hi


def _sample_bracket(
    x: torch.Tensor, dim: int, lo: torch.Tensor, hi: torch.Tensor, count: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Per-slice [low, high] that should contain order statistics ``lo`` and ``hi``."""
    generator = torch.Generator(device=x.device).manual_seed(_SAMPLE_SEED)
    n_picks = max(x.shape[dim] // _SAMPLE_STRIDE, 1)
    picks = torch.randint(0, x.shape[dim], (n_picks,), generator=generator, device=x.device)
    sample = torch.sort(x.index_select(dim, picks), dim=dim).values
    n_sample = (~torch.isnan(sample)).sum(dim)
    total = count.clamp(min=1).double()
    margin = _MARGIN_SIGMAS * math.sqrt(n_picks) / 2 + 1
    first = torch.floor(lo / total * n_sample - margin).long()
    last = torch.ceil(hi / total * n_sample + margin).long()
    top = (n_sample - 1).clamp(min=0)
    first, last = torch.minimum(first.clamp(min=0), top), torch.minimum(last.clamp(min=0), top)
    low = torch.gather(sample, dim, first.unsqueeze(dim)).squeeze(dim)
    high = torch.gather(sample, dim, last.unsqueeze(dim)).squeeze(dim)
    low = torch.where(first == 0, float("-inf"), low)
    high = torch.where(last == top, float("inf"), high)
    return low, high


def _slice_ids(index: torch.Tensor, shape: tuple[int, ...], dim: int) -> torch.Tensor:
    """Row-major id of the slice (all axes but ``dim``) of each multi-index row."""
    ids = torch.zeros(len(index), dtype=torch.int64, device=index.device)
    for axis, size in enumerate(shape):
        if axis != dim:
            ids = ids * size + index[:, axis]
    return ids


def _sort_within(values: torch.Tensor, slice_ids: torch.Tensor) -> torch.Tensor:
    """``values`` grouped by ascending slice id, sorted within each slice."""
    by_value, order = torch.sort(values)
    by_slice = torch.sort(slice_ids[order], stable=True).indices
    return by_value[by_slice]


def _selected_middle_mean(x: torch.Tensor, dim: int, count: torch.Tensor) -> torch.Tensor | None:
    """Mean of the two middle non-NaN values per slice, or None if a bracket missed."""
    lo, hi = _middle_ranks(count, x.shape[dim])
    low, high = _sample_bracket(x, dim, lo, hi, count)
    low_b, high_b = low.unsqueeze(dim), high.unsqueeze(dim)
    below = (x < low_b).sum(dim)
    inside = (x >= low_b) & (x <= high_b)
    n_inside = inside.sum(dim)
    covered = ((below <= lo) & (below + n_inside > hi)) | (count == 0)
    n_selected = int(n_inside.sum())
    if not bool(covered.all()) or n_selected > _MAX_WINDOW_SHARE * x.numel() or n_selected == 0:
        return None
    index = torch.nonzero(inside)
    ordered = _sort_within(x[tuple(index.T)], _slice_ids(index, tuple(x.shape), dim))
    lengths = n_inside.reshape(-1)
    start = torch.cumsum(lengths, 0) - lengths
    last = n_selected - 1
    a = ordered[(start + (lo - below).reshape(-1)).clamp(0, last)]
    b = ordered[(start + (hi - below).reshape(-1)).clamp(0, last)]
    return ((a + b) / 2).reshape(count.shape)


def _nan_median_with_count(x: torch.Tensor, dim: int) -> tuple[torch.Tensor, torch.Tensor]:
    count = (~torch.isnan(x)).sum(dim)
    out = None
    if x.shape[dim] >= _SELECT_MIN_LENGTH and x.numel() >= _SELECT_MIN_SIZE:
        out = _selected_middle_mean(x, dim, count)
        if out is None:
            logger.debug("Median bracket missed for a {} tensor; sorting instead", tuple(x.shape))
    if out is None:
        lo, hi = _middle_ranks(count, x.shape[dim])
        out = _middle_mean(torch.sort(x, dim=dim).values, lo, hi, dim)
    return torch.where(count > 0, out, torch.full_like(out, float("nan"))), count


def nanmedian(x: torch.Tensor, dim: int) -> torch.Tensor:
    """``numpy.nanmedian`` along ``dim``: NaN ignored, all-NaN slices give NaN."""
    return _nan_median_with_count(x, dim)[0]


def median(x: torch.Tensor, dim: int) -> torch.Tensor:
    """``numpy.median`` along ``dim``: any NaN in a slice makes its median NaN."""
    out, count = _nan_median_with_count(x, dim)
    return torch.where(count < x.shape[dim], torch.full_like(out, float("nan")), out)


def pixel_medians(flat: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """NaN-skipping and plain median spectra over the pixel axis, from one selection.

    Args:
        flat: ``(n_pol, n_frange, n_pixel, n_freq)``.

    Returns:
        ``(nanmedian, median)``, each ``(n_pol, n_frange, n_freq)``.
    """
    out, count = _nan_median_with_count(flat, dim=2)
    plain = torch.where(count < flat.shape[2], torch.full_like(out, float("nan")), out)
    return out, plain
