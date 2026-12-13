import numpy as np, json, itertools, warnings
from scipy.optimize import curve_fit
warnings.filterwarnings('ignore')
ref = json.load(open('reference_from_png.json'))['loops']
R = np.array([[ref[str(L)]['peak_MHz'], ref[str(L)]['depth_pct'], ref[str(L)]['fwhm_MHz']] for L in range(1, 14)])
fr = np.load('frames_u16.npy').astype(np.float64); S = fr.sum((2, 3)); cs = np.cumsum(S, 0)
C = cs[:, 0::2] / cs[:, 1::2]
f = np.linspace(2800, 2940, 50)

def lor(x, c, A, x0, w): return c - A * (w / 2) ** 2 / ((x - x0) ** 2 + (w / 2) ** 2)

def fit(y, sel=None, sigma=None, model=lor, p0=None):
    sel = np.ones_like(y, bool) if sel is None else sel
    p0 = p0 or [np.median(y), y.max() - y.min(), f[np.argmin(y)], 10]
    p, _ = curve_fit(model, f[sel], y[sel], p0=p0, sigma=None if sigma is None else sigma[sel], maxfev=50000)
    return p

def score(res):
    d = res - R
    return np.abs(d[1:]).max(0)  # skip loop 1 (first point anomaly)

print('--- window around min (|f - f_min| <= W) ---')
for W in [10, 15, 20, 25, 30, 35, 40, 45, 50, 60]:
    res = []
    for L in range(13):
        y = C[L]; fm = f[np.argmin(y)]
        c, A, x0, w = fit(y, np.abs(f - fm) <= W)
        res.append([x0, 100 * A / c, abs(w)])
    print(W, np.round(score(np.array(res)), 4), np.round(np.array(res)[12], 3))
print('--- drop first k / last k points ---')
for k0, k1 in itertools.product([0, 1, 2, 3, 5], [0, 1, 2, 3]):
    res = []
    for L in range(13):
        y = C[L]; sel = np.zeros(50, bool); sel[k0:50 - k1] = True
        c, A, x0, w = fit(y, sel)
        res.append([x0, 100 * A / c, abs(w)])
    print(k0, k1, np.round(score(np.array(res)), 4))
print('--- per-loop, W=50 ---')
for L in range(13):
    y = C[L]; im = np.argmin(y); fm = f[im]
    sel = np.abs(f - fm) <= 50
    c, A, x0, w = fit(y, sel)
    print(f'{L+1:2d} argmin={im} fmin={fm:.2f} n={sel.sum()} fit={x0:.3f} {100*A/c:.3f} {abs(w):.3f}  ref={R[L]}  diff={np.round([x0-R[L,0],100*A/c-R[L,1],abs(w)-R[L,2]],4)}')
