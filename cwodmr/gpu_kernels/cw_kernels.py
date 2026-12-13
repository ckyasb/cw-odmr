"""Fused one-pixel-per-thread Levenberg-Marquardt fit of the live-software Lorentz model.

Same semantics as cw_fit.fit_live / cw_batchfit.fit_batch:
    model   y = c - A*h/((x-f0)^2+h), h=(w/2)^2       (x = freq - centre, for conditioning)
    window  |f - f[argmin y]| <= half_window
    p0      [median(y), max-min, f[argmin], p0_width]
    report  peak=f0, FWHM=|w|, depth=100*A/c

Two implementations of the identical algorithm:
  * "cuda"  : CUDA C kernel compiled with NVRTC through cupy.RawKernel (float64 or float32)
  * "numba" : numba @njit(parallel=True) -> multi-threaded CPU, no worker processes
Data layout is (N, P) i.e. the (N, H, W) cube flattened: thread p reads y[n*P + p] (coalesced).
"""
from __future__ import annotations

import numpy as np

HALF_WINDOW_MHZ = 50.0
MAXN = 256          # max points per spectrum supported by the kernels
OUT_KEYS = ("offset", "amplitude", "f0", "w", "n_fit_points", "n_iter", "status")

# --------------------------------------------------------------------------------------
# CUDA
# --------------------------------------------------------------------------------------
_CUDA_SRC = r"""
#ifndef NAN
#define NAN (nan(""))
#endif
#define MAXN %(MAXN)d
typedef %(REAL)s real;

__device__ __forceinline__ void model_jac(real x, const real* p, real* m, real* j) {
    real d = x - p[2];
    real h = (real)0.25 * p[3] * p[3];
    real den = d * d + h;
    real g = h / den;
    real den2 = den * den;
    *m = p[0] - p[1] * g;
    j[0] = (real)1;
    j[1] = -g;
    j[2] = -p[1] * ((real)2 * d * h / den2);
    j[3] = -p[1] * ((real)0.5 * p[3] * d * d / den2);
}

__device__ __forceinline__ real model_only(real x, const real* p) {
    real d = x - p[2];
    real h = (real)0.25 * p[3] * p[3];
    return p[0] - p[1] * h / (d * d + h);
}

// Cholesky solve of 4x4 SPD system; returns false if not positive definite
__device__ bool chol4(const real* A, const real* b, real* x) {
    real L[16];
    for (int i = 0; i < 16; ++i) L[i] = 0;
    for (int i = 0; i < 4; ++i) {
        for (int k = 0; k <= i; ++k) {
            real s = A[i * 4 + k];
            for (int q = 0; q < k; ++q) s -= L[i * 4 + q] * L[k * 4 + q];
            if (i == k) {
                if (!(s > 0)) return false;
                L[i * 4 + i] = sqrt(s);
            } else {
                L[i * 4 + k] = s / L[k * 4 + k];
            }
        }
    }
    real z[4];
    for (int i = 0; i < 4; ++i) {
        real s = b[i];
        for (int q = 0; q < i; ++q) s -= L[i * 4 + q] * z[q];
        z[i] = s / L[i * 4 + i];
    }
    for (int i = 3; i >= 0; --i) {
        real s = z[i];
        for (int q = i + 1; q < 4; ++q) s -= L[q * 4 + i] * x[q];
        x[i] = s / L[i * 4 + i];
    }
    return true;
}

extern "C" __global__ void lorentz_lm(const real* __restrict__ Y, const real* __restrict__ X,
                                      int N, long long P, real half_window, real p0_width,
                                      int max_iter, real tol, real* __restrict__ out) {
    long long pix = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (pix >= P) return;
    real y[MAXN];
    bool good[MAXN];
    int ngood = 0, im = -1;
    real ymin = 0, ymax = 0;
    for (int n = 0; n < N; ++n) {
        real v = Y[(long long)n * P + pix];
        y[n] = v;
        good[n] = isfinite(v);
        if (good[n]) {
            if (im < 0 || v < ymin) { ymin = v; im = n; }
            if (ngood == 0 || v > ymax) ymax = v;
            ++ngood;
        }
    }
    real* o = out + pix * 7;
    for (int k = 0; k < 7; ++k) o[k] = NAN;
    if (ngood < 5) { o[6] = -1; return; }
    // median of valid points (insertion sort of a copy)
    real s[MAXN];
    int ns = 0;
    for (int n = 0; n < N; ++n) if (good[n]) {
        real v = y[n]; int q = ns++;
        while (q > 0 && s[q - 1] > v) { s[q] = s[q - 1]; --q; }
        s[q] = v;
    }
    real med = (ns & 1) ? s[ns / 2] : (real)0.5 * (s[ns / 2 - 1] + s[ns / 2]);
    real xm = X[im];
    bool w_in[MAXN];
    int npts = 0;
    for (int n = 0; n < N; ++n) { w_in[n] = good[n] && fabs(X[n] - xm) <= half_window; npts += w_in[n]; }
    o[4] = npts;
    if (npts < 5) { o[6] = -2; return; }
    real p[4] = {med, ymax - ymin, xm, p0_width};
    real cost = 0;
    for (int n = 0; n < N; ++n) if (w_in[n]) { real r = y[n] - model_only(X[n], p); cost += r * r; }
    real lam = (real)1e-3;
    int it = 0, status = 0;
    for (it = 0; it < max_iter; ++it) {
        real JtJ[16], Jtr[4];
        for (int k = 0; k < 16; ++k) JtJ[k] = 0;
        for (int k = 0; k < 4; ++k) Jtr[k] = 0;
        for (int n = 0; n < N; ++n) if (w_in[n]) {
            real m, j[4];
            model_jac(X[n], p, &m, j);
            real r = y[n] - m;
            for (int a = 0; a < 4; ++a) {
                Jtr[a] += j[a] * r;
                for (int b = a; b < 4; ++b) JtJ[a * 4 + b] += j[a] * j[b];
            }
        }
        for (int a = 0; a < 4; ++a) for (int b = 0; b < a; ++b) JtJ[a * 4 + b] = JtJ[b * 4 + a];
        real dg[4];
        for (int a = 0; a < 4; ++a) dg[a] = JtJ[a * 5] > (real)1e-30 ? JtJ[a * 5] : (real)1e-30;
        bool accepted = false;
        real dp[4], tc = cost;
        for (int t = 0; t < 12; ++t) {
            real A[16];
            for (int k = 0; k < 16; ++k) A[k] = JtJ[k];
            for (int a = 0; a < 4; ++a) A[a * 5] += lam * dg[a];
            if (chol4(A, Jtr, dp)) {
                real pt[4] = {p[0] + dp[0], p[1] + dp[1], p[2] + dp[2], p[3] + dp[3]};
                real c2 = 0;
                for (int n = 0; n < N; ++n) if (w_in[n]) { real r = y[n] - model_only(X[n], pt); c2 += r * r; }
                if (isfinite(c2) && c2 <= cost) { accepted = true; tc = c2; break; }
            }
            lam *= 10;
        }
        if (!accepted) { status = 1; break; }            // no downhill step even with huge damping
        lam = lam * (real)0.1 > (real)1e-12 ? lam * (real)0.1 : (real)1e-12;
        bool small_step = true;
        for (int a = 0; a < 4; ++a) {
            real pn = p[a] + dp[a];
            if (fabs(dp[a]) > tol * (fabs(pn) + tol)) small_step = false;
            p[a] = pn;
        }
        bool small_cost = (cost - tc) <= tol * (cost > (real)1e-300 ? cost : (real)1e-300);
        cost = tc;
        if (small_cost && small_step) { status = 2; ++it; break; }
        if (lam > (real)1e16) { status = 3; ++it; break; }
    }
    o[0] = p[0]; o[1] = p[1]; o[2] = p[2]; o[3] = p[3];
    o[5] = it;
    o[6] = status;   // 0: max_iter reached, 1: stalled (converged), 2: converged, 3: lambda overflow
}
"""

_cuda_cache = {}


def _cuda_kernel(dtype):
    import cupy as cp
    key = np.dtype(dtype).name
    if key not in _cuda_cache:
        real = "double" if key == "float64" else "float"
        src = _CUDA_SRC % dict(MAXN=MAXN, REAL=real)
        _cuda_cache[key] = cp.RawKernel(src, "lorentz_lm", options=("-std=c++17",))
    return _cuda_cache[key]


def fit_cuda(x, Y, half_window=HALF_WINDOW_MHZ, p0_width=10.0, max_iter=200, tol=None,
             dtype=np.float64, block=128):
    """x: (N,) centred freqs; Y: (N, P) cupy or numpy array. Returns cupy (P, 7) result array."""
    import cupy as cp
    tol = tol if tol is not None else (1e-12 if np.dtype(dtype) == np.float64 else 1e-6)
    N, P = Y.shape
    assert N <= MAXN
    Yd = cp.ascontiguousarray(cp.asarray(Y, dtype=dtype))
    Xd = cp.asarray(x, dtype=dtype)
    out = cp.empty((P, 7), dtype=dtype)
    ker = _cuda_kernel(dtype)
    real = np.float64 if np.dtype(dtype) == np.float64 else np.float32
    ker(((P + block - 1) // block,), (block,),
        (Yd, Xd, np.int32(N), np.int64(P), real(half_window), real(p0_width), np.int32(max_iter), real(tol), out))
    return out


# --------------------------------------------------------------------------------------
# numba (CPU, threads)
# --------------------------------------------------------------------------------------
_numba_fn = None


def _build_numba():
    global _numba_fn
    if _numba_fn is not None:
        return _numba_fn
    import math

    import numba as nb

    @nb.njit(cache=True, fastmath=False, inline="always")
    def model_only(x, c, a, f0, w):
        d = x - f0
        h = 0.25 * w * w
        return c - a * h / (d * d + h)

    @nb.njit(cache=True, fastmath=False)
    def chol4(A, b, x, L, z):
        for i in range(16):
            L[i] = 0.0
        for i in range(4):
            for k in range(i + 1):
                s = A[i * 4 + k]
                for q in range(k):
                    s -= L[i * 4 + q] * L[k * 4 + q]
                if i == k:
                    if not (s > 0.0):
                        return False
                    L[i * 4 + i] = math.sqrt(s)
                else:
                    L[i * 4 + k] = s / L[k * 4 + k]
        for i in range(4):
            s = b[i]
            for q in range(i):
                s -= L[i * 4 + q] * z[q]
            z[i] = s / L[i * 4 + i]
        for i in range(3, -1, -1):
            s = z[i]
            for q in range(i + 1, 4):
                s -= L[q * 4 + i] * x[q]
            x[i] = s / L[i * 4 + i]
        return True

    @nb.njit(cache=True, parallel=True, fastmath=False)
    def lorentz_lm(Y, X, half_window, p0_width, max_iter, tol, out):
        N, P = Y.shape
        for pix in nb.prange(P):
            y = np.empty(N)
            good = np.empty(N, dtype=np.bool_)
            w_in = np.empty(N, dtype=np.bool_)
            s = np.empty(N)
            p = np.empty(4)
            pt = np.empty(4)
            dp = np.empty(4)
            JtJ = np.empty(16)
            A = np.empty(16)
            Jtr = np.empty(4)
            dg = np.empty(4)
            j = np.empty(4)
            L = np.empty(16)
            z = np.empty(4)
            for k in range(7):
                out[pix, k] = np.nan
            ngood = 0
            im = -1
            ymin = 0.0
            ymax = 0.0
            for n in range(N):
                v = Y[n, pix]
                y[n] = v
                good[n] = math.isfinite(v)
                if good[n]:
                    if im < 0 or v < ymin:
                        ymin = v
                        im = n
                    if ngood == 0 or v > ymax:
                        ymax = v
                    ngood += 1
            if ngood < 5:
                out[pix, 6] = -1
                continue
            ns = 0
            for n in range(N):
                if good[n]:
                    v = y[n]
                    q = ns
                    ns += 1
                    while q > 0 and s[q - 1] > v:
                        s[q] = s[q - 1]
                        q -= 1
                    s[q] = v
            med = s[ns // 2] if (ns & 1) else 0.5 * (s[ns // 2 - 1] + s[ns // 2])
            xm = X[im]
            npts = 0
            for n in range(N):
                w_in[n] = good[n] and abs(X[n] - xm) <= half_window
                if w_in[n]:
                    npts += 1
            out[pix, 4] = npts
            if npts < 5:
                out[pix, 6] = -2
                continue
            p[0] = med
            p[1] = ymax - ymin
            p[2] = xm
            p[3] = p0_width
            cost = 0.0
            for n in range(N):
                if w_in[n]:
                    r = y[n] - model_only(X[n], p[0], p[1], p[2], p[3])
                    cost += r * r
            lam = 1e-3
            status = 0
            it = 0
            while it < max_iter:
                for k in range(16):
                    JtJ[k] = 0.0
                for k in range(4):
                    Jtr[k] = 0.0
                for n in range(N):
                    if w_in[n]:
                        d = X[n] - p[2]
                        h = 0.25 * p[3] * p[3]
                        den = d * d + h
                        g = h / den
                        den2 = den * den
                        r = y[n] - (p[0] - p[1] * g)
                        j[0] = 1.0
                        j[1] = -g
                        j[2] = -p[1] * (2.0 * d * h / den2)
                        j[3] = -p[1] * (0.5 * p[3] * d * d / den2)
                        for a in range(4):
                            Jtr[a] += j[a] * r
                            for b in range(a, 4):
                                JtJ[a * 4 + b] += j[a] * j[b]
                for a in range(4):
                    for b in range(a):
                        JtJ[a * 4 + b] = JtJ[b * 4 + a]
                for a in range(4):
                    dg[a] = JtJ[a * 5] if JtJ[a * 5] > 1e-30 else 1e-30
                accepted = False
                tc = cost
                for t in range(12):
                    for k in range(16):
                        A[k] = JtJ[k]
                    for a in range(4):
                        A[a * 5] += lam * dg[a]
                    if chol4(A, Jtr, dp, L, z):
                        for a in range(4):
                            pt[a] = p[a] + dp[a]
                        c2 = 0.0
                        for n in range(N):
                            if w_in[n]:
                                r = y[n] - model_only(X[n], pt[0], pt[1], pt[2], pt[3])
                                c2 += r * r
                        if math.isfinite(c2) and c2 <= cost:
                            accepted = True
                            tc = c2
                            break
                    lam *= 10.0
                if not accepted:
                    status = 1
                    break
                lam = lam * 0.1 if lam * 0.1 > 1e-12 else 1e-12
                small_step = True
                for a in range(4):
                    pn = p[a] + dp[a]
                    if abs(dp[a]) > tol * (abs(pn) + tol):
                        small_step = False
                    p[a] = pn
                small_cost = (cost - tc) <= tol * (cost if cost > 1e-300 else 1e-300)
                cost = tc
                it += 1
                if small_cost and small_step:
                    status = 2
                    break
                if lam > 1e16:
                    status = 3
                    break
            out[pix, 0] = p[0]
            out[pix, 1] = p[1]
            out[pix, 2] = p[2]
            out[pix, 3] = p[3]
            out[pix, 5] = it
            out[pix, 6] = status

    _numba_fn = lorentz_lm
    return _numba_fn


def fit_numba(x, Y, half_window=HALF_WINDOW_MHZ, p0_width=10.0, max_iter=200, tol=1e-12, threads=None):
    """x: (N,) centred freqs; Y: (N, P) float64 numpy. Returns numpy (P, 7)."""
    import numba as nb
    fn = _build_numba()
    if threads:
        nb.set_num_threads(threads)
    Y = np.ascontiguousarray(Y, dtype=np.float64)
    out = np.empty((Y.shape[1], 7))
    fn(Y, np.asarray(x, dtype=np.float64), float(half_window), float(p0_width), int(max_iter), float(tol), out)
    return out


# --------------------------------------------------------------------------------------
# common front-end
# --------------------------------------------------------------------------------------
def fit_pixels_fast(freqs, cube, engine="cuda", dtype=np.float64, threads=None, half_window=HALF_WINDOW_MHZ,
                    p0_width=10.0, max_iter=200, tol=None):
    """cube (N, H, W) or (N, P) numpy/cupy -> dict of (H, W) numpy maps (same keys as cw_fit.fit_pixels)."""
    freqs = np.asarray(freqs, dtype=np.float64)
    fc = 0.5 * (freqs[0] + freqs[-1])
    x = freqs - fc
    N = cube.shape[0]
    spatial = cube.shape[1:]
    Y = cube.reshape(N, -1)
    if engine == "cuda":
        res = fit_cuda(x, Y, half_window, p0_width, max_iter, tol, dtype).get().astype(np.float64)
    elif engine == "numba":
        res = fit_numba(x, Y, half_window, p0_width, max_iter, 1e-12 if tol is None else tol, threads)
    else:
        raise ValueError(engine)
    c, a, f0, w, npts, nit, status = res.T
    wa = np.abs(w)
    peak = f0 + fc
    ok = (status >= 1) & np.isfinite(res[:, :4]).all(axis=1) & (npts >= 5) & (peak >= freqs[0]) \
        & (peak <= freqs[-1]) & (wa > 0) & (wa < 2 * (freqs[-1] - freqs[0]))
    with np.errstate(divide="ignore", invalid="ignore"):
        maps = dict(peak_MHz=peak, depth_pct=100.0 * a / c, fwhm_MHz=wa, offset=c, amplitude=a,
                    n_fit_points=npts, ok=ok, n_iter=nit, status=status)
    return {k: v.reshape(spatial) for k, v in maps.items()}
