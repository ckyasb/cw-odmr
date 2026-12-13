"""Compare qdmpy baseline pixel maps (96x96, loops 1..13) with the reproduction (scipy, ±50 MHz window).
usage: python compare_with_repro.py RESULTS_QDMPY_DIR REPRO_RESULTS_DIR"""
import json, sys
from pathlib import Path
import numpy as np
from scipy.optimize import curve_fit

qd, rp = Path(sys.argv[1]), Path(sys.argv[2])
ref = np.load(rp / "pixel_fit_loop013.npz")
pix = np.load(rp / "pixel_contrast_cumulative.npy")[-1].astype(np.float64)   # (50, 96, 96)
freqs = np.load(rp / "freqs_MHz.npy")
out = {}
for be in ("scipyfit", "cpufit", "gpufit"):
    f = qd / f"{be}_L013_x1.npz"
    if not f.exists():
        continue
    d = np.load(f)
    pos, fwhm, amp, c = d["pos_0"], d["fwhm_0"], d["amp_0"], d["constant_0"]
    depth = -100 * amp / c
    r = {}
    for name, q, rq in (("peak_MHz", pos, ref["peak_MHz"]), ("fwhm_MHz", fwhm, ref["fwhm_MHz"]),
                        ("depth_pct", depth, ref["depth_pct"])):
        dd = q - rq
        r[name] = dict(qdmpy_median=float(np.nanmedian(q)), repro_median=float(np.nanmedian(rq)),
                       median_diff=float(np.nanmedian(dd)), p05_p95_diff=[float(np.nanpercentile(dd, 5)), float(np.nanpercentile(dd, 95))],
                       qdmpy_pixel_scatter=float(1.4826 * np.nanmedian(np.abs(q - np.nanmedian(q)))))
    r["qdmpy_sigma_pos_median"] = float(np.nanmedian(d["sigma__pos_0"]))
    r["qdmpy_sigma_fwhm_median"] = float(np.nanmedian(d["sigma__fwhm_0"]))
    r["n_nan"] = int(np.isnan(pos).sum())
    out[be] = r
    print(f"--- {be}")
    for k in ("peak_MHz", "fwhm_MHz", "depth_pct"):
        v = r[k]
        print(f"  {k:10s} qdmpy median {v['qdmpy_median']:.3f} | repro median {v['repro_median']:.3f} | "
              f"diff median {v['median_diff']:+.3f} (5-95%: {v['p05_p95_diff'][0]:+.3f}..{v['p05_p95_diff'][1]:+.3f}) | "
              f"qdmpy pixel scatter {v['qdmpy_pixel_scatter']:.3f}")
    print(f"  qdmpy reported sigma: pos median {r['qdmpy_sigma_pos_median']:.3f} MHz, fwhm median {r['qdmpy_sigma_fwhm_median']:.3f} MHz; NaN pixels {r['n_nan']}")

# independent check of the reported sigma: proper curve_fit covariance on the same 49 points (qdmpy drops sweep point 1)
sw = np.load(qd / "gpufit_L013_x1.npz")["sweep_list"]
sel = np.isin(np.round(freqs, 6), np.round(sw, 6))
def lor(x, c, a, f0, w):
    h = (w / 2) ** 2
    return c + a * h / ((x - f0) ** 2 + h)
sig_pos = []
rng = np.random.default_rng(0)
for (i, j) in rng.integers(0, 96, size=(200, 2)):
    y = pix[sel, i, j]
    p, cov = curve_fit(lor, freqs[sel], y, p0=[1.0, -0.15, 2870.0, 15.0])
    sig_pos.append(np.sqrt(cov[2, 2]))
out["curve_fit_sigma_pos_median_200px"] = float(np.median(sig_pos))
print(f"curve_fit (residual-based) sigma(pos), median over 200 pixels: {np.median(sig_pos):.3f} MHz")
Path(qd / "compare_with_repro.json").write_text(json.dumps(out, indent=1))
