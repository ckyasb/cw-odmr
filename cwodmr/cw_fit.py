"""Lorentzian fit that reproduces the numbers printed by the live acquisition software.

Identified by matching all 13 reference PNG annotation boxes (peak position,
contrast depth, FWHM, each to 3 decimals):

    model     y(f) = c - A * (w/2)^2 / ((f - f0)^2 + (w/2)^2)
    fit data  only the points with |f - f[argmin(y)]| <= 50 MHz
              (35 of the 50 points for the 2800-2940 MHz sweep)
    report    Peak position = f0, FWHM = |w|, Contrast depth = 100 * A / c  [%]

A plain fit over all 50 points does NOT reproduce the reference
(FWHM off by ~0.7 MHz, depth by ~0.13 %).
"""
from __future__ import annotations

import os
import warnings
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from scipy.optimize import OptimizeWarning, curve_fit

HALF_WINDOW_MHZ = 50.0
TOL = 1e-12


def lorentz_dip(f, c, a, f0, w):
    hw2 = (w / 2.0) ** 2
    return c - a * hw2 / ((f - f0) ** 2 + hw2)


FIT_KEYS = ("peak_MHz", "depth_pct", "fwhm_MHz", "offset", "amplitude", "n_fit_points", "ok")


def fit_live(freqs: np.ndarray, y: np.ndarray, half_window: float = HALF_WINDOW_MHZ,
             p0_width: float = 10.0) -> dict:
    """Fit one spectrum the way the live software does. Returns a dict (ok=False on failure)."""
    out: dict[str, float | int | bool] = dict.fromkeys(FIT_KEYS, np.nan)
    out["ok"] = False
    good = np.isfinite(y)
    if good.sum() < 5:
        return out
    yg = np.where(good, y, np.inf)
    fm = freqs[int(np.argmin(yg))]
    sel = good & (np.abs(freqs - fm) <= half_window)
    out["n_fit_points"] = int(sel.sum())
    if sel.sum() < 5:
        return out
    yv = y[good]
    p0 = [float(np.median(yv)), float(yv.max() - yv.min()), float(fm), float(p0_width)]
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", OptimizeWarning)
            # tight tolerances: result independent of p0 to ~1e-6 (scipy defaults leave ~5e-5,
            # enough to flip the 3rd printed decimal on rounding edges)
            popt, _ = curve_fit(lorentz_dip, freqs[sel], y[sel], p0=p0, maxfev=20000,
                                xtol=TOL, ftol=TOL, gtol=TOL)
    except (RuntimeError, ValueError):
        return out
    c, a, f0, w = popt
    out.update(peak_MHz=float(f0), depth_pct=float(100.0 * a / c), fwhm_MHz=float(abs(w)),
               offset=float(c), amplitude=float(a))
    out["ok"] = bool(np.all(np.isfinite(popt)) and freqs[0] <= f0 <= freqs[-1] and 0 < abs(w) < 2 * (freqs[-1] - freqs[0]))
    return out


def _fit_rows(args):
    freqs, block, half_window = args          # block: (N, rows, W)
    _, h, w = block.shape
    res = np.full((len(FIT_KEYS), h, w), np.nan)
    for i in range(h):
        for j in range(w):
            r = fit_live(freqs, block[:, i, j], half_window)
            res[:, i, j] = [float(r[k]) for k in FIT_KEYS]
    return res


def fit_pixels(freqs: np.ndarray, cube: np.ndarray, half_window: float = HALF_WINDOW_MHZ,
               workers: int | None = None) -> dict[str, np.ndarray]:
    """Fit every pixel spectrum. cube: (N, H, W). Returns {key: (H, W) map}."""
    _, h, _ = cube.shape
    workers = workers or os.cpu_count() or 1
    rows_per = max(1, h // (workers * 2))
    blocks = [(freqs, np.ascontiguousarray(cube[:, i:i + rows_per]), half_window)
              for i in range(0, h, rows_per)]
    if workers == 1:
        parts = [_fit_rows(b) for b in blocks]
    else:
        with ProcessPoolExecutor(max_workers=workers) as ex:
            parts = list(ex.map(_fit_rows, blocks))
    res = np.concatenate(parts, axis=1)
    maps = {k: res[i] for i, k in enumerate(FIT_KEYS)}
    maps["ok"] = maps["ok"].astype(bool)
    return maps
