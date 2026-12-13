#!/usr/bin/env python
"""What does a loop-bootstrap do on this data?  (analysis demo, not an optimization)

1. per-loop (NOT cumulative) whole-image fits -> is there drift between loops?
2. whole-image bootstrap over the 13 loops (resample loops with replacement) + jackknife
3. per-pixel bootstrap on a random subset of pixels; compare with curve_fit's covariance sigma
   and with the pixel-to-pixel scatter
usage: python bootstrap_demo.py RAW_DIR OUT_JSON [B_whole] [B_pix] [n_pix] [workers]
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
from scipy import stats
from scipy.optimize import curve_fit

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import cw_core  # noqa: E402
import cw_fit  # noqa: E402
import cw_io  # noqa: E402

Q = ("peak_MHz", "fwhm_MHz", "depth_pct")


def main():
    raw, outp = sys.argv[1], sys.argv[2]
    B_whole = int(sys.argv[3]) if len(sys.argv) > 3 else 2000
    B_pix = int(sys.argv[4]) if len(sys.argv) > 4 else 200
    n_pix = int(sys.argv[5]) if len(sys.argv) > 5 else 400
    workers = int(sys.argv[6]) if len(sys.argv) > 6 else 16
    ds = cw_io.load_dataset(raw)
    fr = ds.frames.astype(np.float64)                  # (L, 100, H, W)
    L = fr.shape[0]
    freqs = cw_core.frequencies()
    S = fr[:, 0::2].sum(axis=(2, 3))                   # (L, 50) whole-image sums per loop
    R = fr[:, 1::2].sum(axis=(2, 3))
    out = {}

    # 1. drift: each loop fitted on its own
    per = [cw_fit.fit_live(freqs, S[k] / R[k]) for k in range(L)]
    out["per_loop"] = [{q: p[q] for q in Q} for p in per]
    out["drift"] = {}
    for q in Q:
        v = np.array([p[q] for p in per])
        lr = stats.linregress(np.arange(1, L + 1), v)
        out["drift"][q] = dict(slope_per_loop=lr.slope, p_value=lr.pvalue, std_between_loops=float(v.std(ddof=1)))

    full = cw_fit.fit_live(freqs, S.sum(0) / R.sum(0))
    out["full_estimate"] = {q: full[q] for q in Q}

    # 2. whole-image bootstrap + jackknife
    rng = np.random.default_rng(12345)
    t = time.perf_counter()
    boot = []
    for _ in range(B_whole):
        idx = rng.integers(0, L, L)
        r = cw_fit.fit_live(freqs, S[idx].sum(0) / R[idx].sum(0))
        boot.append([r[q] for q in Q])
    tw = time.perf_counter() - t
    boot = np.array(boot)
    jack = np.array([[cw_fit.fit_live(freqs, np.delete(S, k, 0).sum(0) / np.delete(R, k, 0).sum(0))[q] for q in Q]
                     for k in range(L)])
    jk_se = np.sqrt((L - 1) / L * ((jack - jack.mean(0)) ** 2).sum(0))
    out["whole_bootstrap"] = {q: dict(se=float(boot[:, i].std(ddof=1)), ci95=[float(v) for v in np.percentile(boot[:, i], [2.5, 97.5])],
                                      bias=float(boot[:, i].mean() - full[q]), jackknife_se=float(jk_se[i]))
                              for i, q in enumerate(Q)}
    out["whole_bootstrap_seconds"] = tw
    out["B_whole"] = B_whole

    # curve_fit covariance sigma for the whole image (same window as the live fit)
    y = S.sum(0) / R.sum(0)
    fm = freqs[np.argmin(y)]
    sel = np.abs(freqs - fm) <= cw_fit.HALF_WINDOW_MHZ
    p, cov = curve_fit(cw_fit.lorentz_dip, freqs[sel], y[sel], p0=[np.median(y), y.max() - y.min(), fm, 10.0])
    out["whole_curve_fit_sigma"] = dict(peak_MHz=float(np.sqrt(cov[2, 2])), fwhm_MHz=float(np.sqrt(cov[3, 3])))

    # 3. per-pixel bootstrap on a random pixel subset: cube (50, B_pix, n_pix) -> fit_pixels
    H, W = fr.shape[2:]
    pr = rng.choice(H * W, n_pix, replace=False)
    Sp = fr[:, 0::2].reshape(L, 50, -1)[:, :, pr]       # (L, 50, n_pix)
    Rp = fr[:, 1::2].reshape(L, 50, -1)[:, :, pr]
    idx = rng.integers(0, L, (B_pix, L))
    cube = np.empty((50, B_pix, n_pix))
    for b in range(B_pix):
        cube[:, b, :] = Sp[idx[b]].sum(0) / Rp[idx[b]].sum(0)
    t = time.perf_counter()
    maps = cw_fit.fit_pixels(freqs, cube, workers=workers)
    tp = time.perf_counter() - t
    full_pix = cw_fit.fit_pixels(freqs, (Sp.sum(0) / Rp.sum(0))[:, None, :], workers=workers)
    se = {q: np.nanstd(np.where(maps["ok"], maps[q], np.nan), axis=0, ddof=1) for q in Q}
    cf_sig = []
    for k in range(min(n_pix, 200)):
        yk = Sp[:, :, k].sum(0) / Rp[:, :, k].sum(0)
        fmk = freqs[np.argmin(yk)]
        s2 = np.abs(freqs - fmk) <= cw_fit.HALF_WINDOW_MHZ
        _, ck = curve_fit(cw_fit.lorentz_dip, freqs[s2], yk[s2], p0=[np.median(yk), yk.max() - yk.min(), fmk, 10.0])
        cf_sig.append([np.sqrt(ck[2, 2]), np.sqrt(ck[3, 3])])
    cf_sig = np.array(cf_sig)
    fp = {q: full_pix[q][0] for q in Q}
    out["pixel_bootstrap"] = dict(
        B=B_pix, n_pix=n_pix, n_fits=B_pix * n_pix, seconds=tp, fits_per_s=B_pix * n_pix / tp, workers=workers,
        ok_fraction=float(maps["ok"].mean()),
        median_se={q: float(np.nanmedian(se[q])) for q in Q},
        median_curve_fit_sigma=dict(peak_MHz=float(np.median(cf_sig[:, 0])), fwhm_MHz=float(np.median(cf_sig[:, 1]))),
        pixel_scatter_of_full_estimate={q: float(1.4826 * np.median(np.abs(fp[q] - np.median(fp[q])))) for q in Q},
    )
    Path(outp).write_text(json.dumps(out, indent=1, default=float))

    print("1) drift between loops (each loop fitted alone):")
    for q in Q:
        d = out["drift"][q]
        print(f"   {q:10s} slope {d['slope_per_loop']:+.4f}/loop  p={d['p_value']:.3g}  loop-to-loop std {d['std_between_loops']:.4f}")
    print(f"2) whole image, B={B_whole} ({tw:.1f}s):")
    for q in Q:
        w = out["whole_bootstrap"][q]
        print(f"   {q:10s} full {full[q]:.3f}  boot SE {w['se']:.4f}  95% CI [{w['ci95'][0]:.3f}, {w['ci95'][1]:.3f}]  "
              f"bias {w['bias']:+.4f}  jackknife SE {w['jackknife_se']:.4f}")
    print(f"   curve_fit sigma: peak {out['whole_curve_fit_sigma']['peak_MHz']:.4f}  fwhm {out['whole_curve_fit_sigma']['fwhm_MHz']:.4f}")
    pb = out["pixel_bootstrap"]
    print(f"3) per pixel, B={B_pix} x {n_pix} px = {pb['n_fits']} fits in {tp:.1f}s ({pb['fits_per_s']:.0f} fits/s, {workers} procs), ok {pb['ok_fraction']:.4f}")
    for q in Q:
        extra = f"  curve_fit σ {pb['median_curve_fit_sigma'][q]:.3f}" if q in pb["median_curve_fit_sigma"] else ""
        print(f"   {q:10s} median boot SE {pb['median_se'][q]:.3f}{extra}  pixel scatter {pb['pixel_scatter_of_full_estimate'][q]:.3f}")


if __name__ == "__main__":
    main()
