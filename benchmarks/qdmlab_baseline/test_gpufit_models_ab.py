#!/usr/bin/env python
"""Original vs modified libGpufit.so through the host interface, across code paths.

usage: test_gpufit_models_ab.py NEW_LIB [NAME_FILTER]

Each case fits the same synthetic data with both libraries and requires bitwise-equal
parameters, states, chi-squares and iteration counts. Cases cover the fused one-warp-per-fit
evaluation (<= 64 points, ESR-specialised and generic model dispatch), the separate kernels
(> 64 points), several blocks per fit (no active set), LSE and MLE, constraints, weights,
partially fixed parameters, and 1-6 fitted parameters for the fused step.
"""
import ctypes
import sys

import numpy as np
import pygpufit.gpufit as gf

from qdmpy.fitting.models import ESR14N, ESR15N, ESRSINGLE

LSE, MLE = 0, 1
P = ctypes.c_void_p


def bind(lib):
    f = lib.gpufit_constrained
    f.argtypes = [ctypes.c_size_t, ctypes.c_size_t, P, P, ctypes.c_int, P, P, P, ctypes.c_float,
                  ctypes.c_int, P, ctypes.c_int, ctypes.c_size_t, P, P, P, P, P]
    f.restype = ctypes.c_int
    lib.gpufit_get_last_error.restype = ctypes.c_char_p
    return lib


def ptr(a):
    return None if a is None else a.ctypes.data


def fit(lib, data, weights, model_id, init, constraints, ctypes_, estimator, to_fit, user_info):
    n, m = data.shape
    out_p = np.empty_like(init)
    st = np.empty(n, np.int32)
    chi = np.empty(n, np.float32)
    it = np.empty(n, np.int32)
    status = lib.gpufit_constrained(
        n, m, ptr(data), ptr(weights), model_id, ptr(init), ptr(constraints), ptr(ctypes_),
        np.float32(1e-6), 200, ptr(to_fit), estimator,
        0 if user_info is None else user_info.nbytes, ptr(user_info),
        ptr(out_p), ptr(st), ptr(chi), ptr(it))
    if status != 0:
        raise RuntimeError(lib.gpufit_get_last_error().decode())
    return out_p, st, chi, it


def gauss1d(rng, n, m):
    x = np.arange(m, dtype=np.float32)
    true = np.column_stack([rng.uniform(50, 200, n), rng.uniform(m * 0.3, m * 0.7, n),
                            rng.uniform(m * 0.05, m * 0.15, n), rng.uniform(5, 20, n)])
    y = true[:, :1] * np.exp(-(x - true[:, 1:2]) ** 2 / (2 * true[:, 2:3] ** 2)) + true[:, 3:4]
    return y, true, None


def gauss2d(rng, n, size):
    yy, xx = np.mgrid[0:size, 0:size].astype(np.float32)
    true = np.column_stack([rng.uniform(50, 200, n), rng.uniform(size * 0.4, size * 0.6, n),
                            rng.uniform(size * 0.4, size * 0.6, n), rng.uniform(size * 0.08, size * 0.15, n),
                            rng.uniform(5, 20, n)])
    r2 = (xx.ravel() - true[:, 1:2]) ** 2 + (yy.ravel() - true[:, 2:3]) ** 2
    y = true[:, :1] * np.exp(-r2 / (2 * true[:, 3:4] ** 2)) + true[:, 4:5]
    return y, true, None


def linear(rng, n, m):
    x = np.arange(m, dtype=np.float32)
    true = np.column_stack([rng.uniform(10, 50, n), rng.uniform(0.5, 2, n)])
    return true[:, :1] + true[:, 1:2] * x, true, None


def esr(model, n_params):
    def make(rng, n, m):
        f = np.linspace(2.837, 2.850, m)
        c = rng.uniform(f[10], f[-10], n)
        cols = [c, rng.uniform(3e-4, 1e-3, n)] + [rng.uniform(0.005, 0.02, n) for _ in range(n_params - 3)] \
            + [rng.uniform(-0.01, 0.01, n)]
        true = np.column_stack(cols)
        y = 1000 * model.func(f, true)   # counts-like scale so MLE is meaningful
        true[:, 2:] *= 1.0
        return y, true, f.astype(np.float32)
    return make


def run_case(libs, name, maker, n, m, model_id, estimator, rng, *, constrained=False, weighted=False,
             fixed=None):
    y, true, user_info = maker(rng, n, m)
    if estimator == MLE:
        data = rng.poisson(np.clip(y, 1e-3, None)).astype(np.float32)
    else:
        data = (y + rng.normal(0, 0.02 * np.abs(y).mean(), y.shape)).astype(np.float32)
    if user_info is not None and model_id in (15, 16, 17):
        data = (data / 1000).astype(np.float32) if estimator == LSE else data
    init = (true * rng.uniform(0.9, 1.1, true.shape)).astype(np.float32)
    if model_id in (15, 16, 17):
        init[:, 0] = true[:, 0] + rng.normal(0, 3e-4, n)
        if estimator == MLE:
            init[:, -1] = 999 + true[:, -1]
    n_params = init.shape[1]
    to_fit = np.ones(n_params, np.int32)
    if fixed is not None:
        to_fit[fixed] = 0
    cons = types = None
    if constrained:
        lo, hi = true.min(0) - 0.5 * np.abs(true.min(0)), true.max(0) + 0.5 * np.abs(true.max(0))
        cons = np.tile(np.ravel(np.column_stack([lo, hi])), (n, 1)).astype(np.float32)
        types = np.full(n_params, 3, np.int32)
        types[-1] = 1
    weights = rng.uniform(0.5, 1.5, data.shape).astype(np.float32) if weighted else None
    if not isinstance(libs, list):   # single library: return its outputs (determinism test)
        return fit(libs, data, weights, model_id, init, cons, types, estimator, to_fit, user_info)
    res = [fit(lib, data, weights, model_id, init, cons, types, estimator, to_fit, user_info) for lib in libs]
    same = all(np.array_equal(a, b) for a, b in zip(*res))
    it = res[0][3]
    detail = ""
    if not same:
        differ = np.any(res[0][0] != res[1][0], axis=1) | (res[0][1] != res[1][1])
        rel = np.abs(res[0][0] - res[1][0]) / np.maximum(np.abs(res[0][0]), 1e-30)
        detail = (f" | {int(differ.sum())} fits differ, max rel param diff {np.nanmax(rel):.2e}, "
                  f"median over differing {np.nanmedian(rel[differ].max(axis=1)):.2e}")
    print(f"{'OK  ' if same else 'FAIL'} {name:46s} n={n} points={m} est={'MLE' if estimator else 'LSE'} "
          f"iters {it.min()}-{it.max()}{detail}")
    return same


def main():
    libs = [bind(gf.lib), bind(ctypes.CDLL(sys.argv[1]))]
    rng = np.random.default_rng(7)
    cases = [
        ("gauss1d 30 pts (fused, generic dispatch)", gauss1d, 20000, 30, 0),
        ("gauss1d 100 pts (separate kernels)", gauss1d, 20000, 100, 0),
        ("gauss2d 7x7 (fused, 5 params)", gauss2d, 20000, 7, 1),
        ("gauss2d 21x21 (separate kernels)", gauss2d, 5000, 21, 1),
        ("gauss2d 70x70 (several blocks per fit)", gauss2d, 500, 70, 1),
        ("linear 40 pts (2 params)", linear, 20000, 40, 5),
        ("esr14n 51 pts", esr(ESR14N(), 6), 20000, 51, 15),
        ("esr15n 51 pts", esr(ESR15N(), 5), 20000, 51, 16),
        ("esrsingle 51 pts", esr(ESRSINGLE(), 4), 20000, 51, 17),
    ]
    only = sys.argv[2] if len(sys.argv) > 2 else ""
    ok = True
    for name, maker, n, m, mid in cases:
        if only not in name:
            continue
        pts = m * m if maker is gauss2d else m
        mk = (lambda rng, n, _m, maker=maker, m=m: maker(rng, n, m))
        for est in (LSE, MLE):
            if mid == 5 and est == MLE:
                continue
            ok &= run_case(libs, name, mk, n, pts, mid, est, rng)
            ok &= run_case(libs, name + " +constraints", mk, n, pts, mid, est, rng, constrained=True)
        ok &= run_case(libs, name + " +weights", mk, n, pts, mid, LSE, rng, weighted=True)
        ok &= run_case(libs, name + " +param0 fixed", mk, n, pts, mid, LSE, rng, fixed=[0] if mid != 15 else [2])
    print("ALL BITWISE EQUAL" if ok else "MISMATCHES FOUND")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()

