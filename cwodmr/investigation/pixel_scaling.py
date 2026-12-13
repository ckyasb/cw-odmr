#!/usr/bin/env python
"""How do per-pixel fit precision and compute time scale with pixel count?

(1) precision: bin the real 96x96 frames k x k (k = 1, 2, 4, 8) -> fewer, bigger pixels
    with k^2 more photons each; measure robust scatter of the fitted maps.
    Extrapolate to *smaller* pixels (higher resolution) with the same loops.
(2) compute: tile the real frames to (96*m)^2 pixels and time the per-pixel fits.

  OMP_NUM_THREADS=1 python pixel_scaling.py RAW_DIR OUT_JSON [workers]
"""
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import cw_core  # noqa: E402
import cw_fit  # noqa: E402
import cw_io  # noqa: E402


def robust_std(x):
    x = x[np.isfinite(x)]
    return float(1.4826 * np.median(np.abs(x - np.median(x))))


def main():
    raw, outp = sys.argv[1], sys.argv[2]
    workers = int(sys.argv[3]) if len(sys.argv) > 3 else 32
    ds = cw_io.load_dataset(raw)
    fr = ds.frames.astype(np.float64)          # (L, 100, 96, 96)
    freqs = cw_core.frequencies()
    L, NF, H, W = fr.shape
    out = dict(precision={}, compute={})

    # frame-to-frame noise per pixel, from off-resonance points (first/last 10 pairs) of loop 1
    sig, ref = fr[0, 0::2], fr[0, 1::2]
    off = np.r_[0:10, 40:50]
    rel = (sig[off] - ref[off]) / ref[off]                # (20, H, W) ~ noise of one S/R ratio
    out["single_ratio_noise_per_pixel"] = float(np.std(rel - rel.mean(0), ddof=1) * np.sqrt(20 / 19))
    out["mean_counts_per_pixel_per_frame"] = float(fr.mean())

    for k in (1, 2, 4, 8):
        b = fr.reshape(L, NF, H // k, k, W // k, k).sum(axis=(3, 5))
        s = np.cumsum(b[:, 0::2], 0)[-1]
        r = np.cumsum(b[:, 1::2], 0)[-1]
        cube = s / r
        t = time.perf_counter()
        maps = cw_fit.fit_pixels(freqs, cube, workers=workers)
        dt = time.perf_counter() - t
        ok = maps["ok"]
        rec = dict(shape=list(cube.shape[1:]), n_ok=int(ok.sum()), fit_s=dt)
        for q in ("peak_MHz", "fwhm_MHz", "depth_pct"):
            m = np.where(ok, maps[q], np.nan)
            rec[f"median_{q}"] = float(np.nanmedian(m))
            rec[f"robust_std_{q}"] = robust_std(m)
        out["precision"][k] = rec
        print(f"bin {k}: {cube.shape[1]}x{cube.shape[2]}  ok {ok.sum()}/{ok.size}  "
              f"σ(peak)={rec['robust_std_peak_MHz']:.4f} MHz  σ(FWHM)={rec['robust_std_fwhm_MHz']:.4f} MHz  "
              f"σ(depth)={rec['robust_std_depth_pct']:.4f} %", flush=True)

    s = np.cumsum(fr[:, 0::2], 0)[-1]
    r = np.cumsum(fr[:, 1::2], 0)[-1]
    base = s / r                                          # (50, 96, 96) real spectra
    for m in (1, 2, 4, 8):
        cube = np.tile(base, (1, m, m))
        t = time.perf_counter()
        maps = cw_fit.fit_pixels(freqs, cube, workers=workers)
        dt = time.perf_counter() - t
        n = cube.shape[1] * cube.shape[2]
        out["compute"][m] = dict(shape=list(cube.shape[1:]), n_pixels=n, fit_s=dt, px_per_s=n / dt,
                                 n_ok=int(maps["ok"].sum()))
        print(f"tile {m}: {cube.shape[1]}x{cube.shape[2]} = {n} px  fit {dt:.2f}s  ({n/dt:.0f} px/s)", flush=True)
    Path(outp).write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
