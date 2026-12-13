"""Batched Levenberg-Marquardt fit of the live-software Lorentz model for MANY pixels at once.

Same semantics as `cw_fit.fit_live` (which calls scipy per pixel):
    model   y = c - A * h / ((f - f0)^2 + h),   h = (w/2)^2
    window  per pixel: only points with |f - f[argmin(y)]| <= 50 MHz
    p0      [median(y), max(y)-min(y), f[argmin(y)], 10 MHz]
    report  peak = f0, FWHM = |w|, depth = 100 * A / c

but all pixels are iterated together as arrays: no Python loop over pixels and
no worker processes.  Works with numpy (CPU) or cupy (GPU) through `xp`.
Converged pixels are frozen (compacted out of the working set).
"""
from __future__ import annotations

import math
from concurrent.futures import ThreadPoolExecutor

import numpy as np

HALF_WINDOW_MHZ = 50.0
KEYS = ("peak_MHz", "depth_pct", "fwhm_MHz", "offset", "amplitude", "n_fit_points", "ok", "n_iter")


def _get_xp(backend: str):
    if backend == "numpy":
        return np
    if backend == "cupy":
        import cupy
        return cupy
    raise ValueError(backend)


def _model_and_jac(xp, x, p):
    """x: (N,) centred freqs; p: (P,4) -> model (P,N), jac (4, P, N)."""
    c, a, f0, w = (p[:, k:k + 1] for k in range(4))
    d = x[None, :] - f0
    h = 0.25 * w * w
    den = d * d + h
    g = h / den
    model = c - a * g
    den2 = den * den
    jc = xp.ones_like(model)
    ja = -g
    jf0 = -a * (2.0 * d * h / den2)
    jw = -a * (0.5 * w * d * d / den2)
    return model, (jc, ja, jf0, jw)


def _normal_eq(xp, jac, r, m):
    """JtJ (P,4,4) and Jt r (P,4) with window mask m (P,N) applied."""
    jm = [j * m for j in jac]
    P = r.shape[0]
    jtj = xp.empty((P, 4, 4), dtype=r.dtype)
    for i in range(4):
        for k in range(i, 4):
            v = (jm[i] * jac[k]).sum(axis=1)
            jtj[:, i, k] = v
            jtj[:, k, i] = v
    jtr = xp.stack([(j * r).sum(axis=1) for j in jm], axis=1)
    return jtj, jtr


def _lm(xp, x, y, m, p, max_iter, tol):
    """Batched LM on (P,N) data; returns params (P,4), iterations (P,), success (P,)."""
    P = y.shape[0]
    lam = xp.full((P,), 1e-3, dtype=y.dtype)
    model, jac = _model_and_jac(xp, x, p)
    r = (y - model) * m
    cost = (r * r).sum(axis=1)
    active = xp.arange(P)
    n_iter = xp.zeros((P,), dtype=np.int32)
    done = xp.zeros((P,), dtype=bool)
    eye = xp.eye(4, dtype=y.dtype)
    for it in range(max_iter):
        if active.size == 0:
            break
        pa, ya, ma, la, ca = p[active], y[active], m[active], lam[active], cost[active]
        model, jac = _model_and_jac(xp, x, pa)
        ra = (ya - model) * ma
        jtj, jtr = _normal_eq(xp, jac, ra, ma)
        diag = xp.diagonal(jtj, axis1=1, axis2=2)
        diag = xp.maximum(diag, 1e-30)
        # inner loop: increase lambda until the step lowers the cost (per pixel)
        accepted = xp.zeros((active.size,), dtype=bool)
        step = xp.zeros_like(pa)
        new_cost = ca.copy()
        for _ in range(12):
            a_mat = jtj + (la[:, None] * diag)[:, :, None] * eye[None]
            try:
                dp = xp.linalg.solve(a_mat, jtr[:, :, None])[:, :, 0]
            except Exception:  # singular systems -> fall back to lstsq-ish damping
                dp = xp.linalg.solve(a_mat + 1e-12 * eye[None], jtr[:, :, None])[:, :, 0]
            trial = pa + dp
            tm, _ = _model_and_jac(xp, x, trial)
            tr = (ya - tm) * ma
            tc = (tr * tr).sum(axis=1)
            good = (tc <= ca) & xp.isfinite(tc) & ~accepted
            step = xp.where(good[:, None], dp, step)
            new_cost = xp.where(good, tc, new_cost)
            accepted |= good
            la = xp.where(accepted, la, la * 10.0)
            if bool(accepted.all()):
                break
        la = xp.where(accepted, xp.maximum(la * 0.1, 1e-12), la)
        pa_new = pa + step
        # convergence (MINPACK-like): small relative cost reduction AND small relative step,
        # or no acceptable step even with huge damping
        rel_cost = (ca - new_cost) <= tol * xp.maximum(ca, 1e-300)
        rel_step = (xp.abs(step) <= tol * (xp.abs(pa_new) + tol)).all(axis=1)
        conv = (accepted & rel_cost & rel_step) | ~accepted | (la > 1e16)
        p[active] = pa_new
        cost[active] = new_cost
        lam[active] = la
        n_iter[active] = it + 1
        done[active[conv]] = True
        active = active[~conv]
    success = done & xp.isfinite(p).all(axis=1)
    return p, n_iter, success


def fit_batch(freqs, cube, backend: str = "numpy", half_window: float = HALF_WINDOW_MHZ,
              p0_width: float = 10.0, max_iter: int = 200, tol: float | None = None,
              dtype=np.float64, chunk: int = 262144, threads: int = 1) -> dict:
    """Fit all pixels of cube (N, H, W) [or (N, P)]. Returns {key: (H, W) numpy map}."""
    xp = _get_xp(backend)
    N = cube.shape[0]
    spatial = cube.shape[1:]
    P = int(np.prod(spatial))
    tol = tol if tol is not None else (1e-12 if np.dtype(dtype) == np.float64 else 1e-6)
    fc = 0.5 * (float(freqs[0]) + float(freqs[-1]))   # centre x for conditioning (matters in float32)
    x_host = np.asarray(freqs, dtype=np.float64) - fc
    Y_all = np.asarray(cube).reshape(N, P).T           # (P, N) view on host (or device)
    out = {k: np.full(P, np.nan) for k in KEYS}

    def run(s):
        e = min(P, s + chunk)
        x = xp.asarray(x_host, dtype=dtype)
        y = xp.asarray(Y_all[s:e], dtype=dtype)
        good = xp.isfinite(y)
        yinf = xp.where(good, y, xp.inf)
        im = xp.argmin(yinf, axis=1)
        fm = x[im]
        m = (good & (xp.abs(x[None, :] - fm[:, None]) <= half_window)).astype(dtype)
        y0 = xp.where(good, y, 0)
        # p0 exactly as fit_live: median / max-min over all valid points
        ymed = xp.nanmedian(xp.where(good, y, xp.nan), axis=1) if bool((~good).any()) else xp.median(y, axis=1)
        ymax = xp.where(good, y, -xp.inf).max(axis=1)
        ymin = yinf.min(axis=1)
        p = xp.stack([ymed, ymax - ymin, fm, xp.full_like(fm, p0_width)], axis=1).astype(dtype)
        p, n_iter, succ = _lm(xp, x, y0, m, p, max_iter, tol)
        c, a, f0, w = (p[:, k] for k in range(4))
        npts = m.sum(axis=1)
        w_abs = xp.abs(w)
        ok = succ & (npts >= 5) & (f0 + fc >= float(freqs[0])) & (f0 + fc <= float(freqs[-1])) \
            & (w_abs > 0) & (w_abs < 2 * (float(freqs[-1]) - float(freqs[0])))
        res = dict(peak_MHz=f0 + fc, depth_pct=100.0 * a / c, fwhm_MHz=w_abs, offset=c, amplitude=a,
                   n_fit_points=npts, ok=ok, n_iter=n_iter)
        for k, v in res.items():
            v = v.get() if hasattr(v, "get") else v
            out[k][s:e] = v
        return e - s

    starts = list(range(0, P, chunk))
    if threads > 1 and backend == "numpy" and len(starts) > 1:
        with ThreadPoolExecutor(max_workers=threads) as ex:   # numpy releases the GIL in array ops
            list(ex.map(run, starts))
    else:
        for s in starts:
            run(s)
    maps = {k: v.reshape(spatial) for k, v in out.items()}
    maps["ok"] = maps["ok"].astype(bool)
    return maps


def default_chunk(P: int, threads: int) -> int:
    """Split work evenly over threads, but keep chunks reasonably large."""
    return max(4096, int(math.ceil(P / max(1, threads))))
