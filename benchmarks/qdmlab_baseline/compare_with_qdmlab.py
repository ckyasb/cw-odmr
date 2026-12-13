#!/usr/bin/env python
"""Compare a qdmpy-core baseline run with the QDMlab results shipped in the Dataverse dataset.

usage: compare_with_qdmlab.py RUN_NPZ QDMLAB_BIN_DIR OUT_JSON
  RUN_NPZ        output of run_qdmpycore_baseline.py (p_center (n_pol, n_frange, H, W) in GHz,
                 b111_remanent / b111_induced in uT)
  QDMLAB_BIN_DIR e.g. ".../Mar6_2020/4x4Binned" containing run_0000{0,1}.matdeltaBFit.mat
                 and B111dataToPlot.mat (QDMlab: GHz, gauss)

Conventions (qdmpy-core CLAUDE.md / QDMlab):
  pol_0 = run_00000 (negative bias), pol_1 = run_00001; frange_0 = Resonance1 (low), frange_1 = Resonance2
  b111_remanent [uT] == 100 * B111ferro [G];  b111_induced [uT] == -100 * B111para [G]
"""
import json
import sys
from pathlib import Path

import numpy as np
import scipy.io as sio

G_TO_UT = 100.0
# a pixel "disagrees" when its center differs by > 0.5 MHz (~15x the pixel scatter, well below
# the 2.158 MHz 14N hyperfine spacing) or its B111 by > 10 uT (~ 0.56 MHz / (2 * 28.024 GHz/T))
CENTER_OUTLIER_MHZ = 0.5
B111_OUTLIER_UT = 10.0


def stats(a, b, scale=1.0, mask=None, outlier=None):
    """Summary of a - b (scaled), plus correlation, on finite & unmasked pixels.

    outlier: |a - b| threshold (same units) defining a disagreeing pixel; the fraction above it
    and the correlation on the remaining pixels are reported.
    """
    a = np.asarray(a, float) * scale
    b = np.asarray(b, float) * scale
    ok = np.isfinite(a) & np.isfinite(b)
    if mask is not None:
        ok &= mask
    d = a[ok] - b[ok]
    ad = np.abs(d)
    extra = {}
    if outlier is not None:
        inl = ad <= outlier
        extra = dict(outlier_threshold=outlier, outlier_fraction=float(1 - inl.mean()),
                     n_outliers=int((~inl).sum()),
                     corr_inliers=float(np.corrcoef(a[ok][inl], b[ok][inl])[0, 1]),
                     abs_p99_inliers=float(np.percentile(ad[inl], 99)))
    return extra | dict(
        n=int(ok.sum()),
        median_diff=float(np.median(d)),
        mad_diff=float(1.4826 * np.median(np.abs(d - np.median(d)))),
        abs_p50=float(np.percentile(ad, 50)), abs_p99=float(np.percentile(ad, 99)),
        abs_max=float(ad.max()),
        corr=float(np.corrcoef(a[ok], b[ok])[0, 1]) if ok.sum() > 2 and a[ok].std() > 0 and b[ok].std() > 0 else None,
        ref_robust_std=float(1.4826 * np.median(np.abs(b[ok] - np.median(b[ok])))),
        ours_robust_std=float(1.4826 * np.median(np.abs(a[ok] - np.median(a[ok])))),
    )


def main():
    run_npz, qdir, outp = sys.argv[1], Path(sys.argv[2]), sys.argv[3]
    r = np.load(run_npz)
    # qdmpy-core deliberately flips y on load (src/qdmpy/odmr/io.py:185, "align with camera
    # images"); QDMlab arrays keep the instrument order -> flip ours back before comparing.
    center = r["p_center"][..., ::-1, :]   # (n_pol, n_frange, H, W), GHz
    width = r["p_width"][..., ::-1, :]
    rem = r["b111_remanent"][::-1]
    ind = r["b111_induced"][::-1]
    q = [sio.loadmat(qdir / f"run_0000{p}.matdeltaBFit.mat") for p in (0, 1)]
    b = sio.loadmat(qdir / "B111dataToPlot.mat")
    H, W = b["B111ferro"].shape
    assert center.shape[-2:] == (H, W), (center.shape, (H, W))
    # 4x4 QDMlab outputs flag bad pixels as 'fitFailed', the 1x1 outputs as 'pixelAlerts'
    flag_key = "fitFailed" if "fitFailed" in b else "pixelAlerts"
    failed = np.zeros((H, W), bool)
    for m in (b, q[0], q[1]):
        if flag_key in m:
            failed |= m[flag_key].astype(bool)
    good = ~failed

    out: dict = dict(run=run_npz, qdmlab_dir=str(qdir), shape=[H, W], qdmlab_flag=flag_key,
               qdmlab_fitFailed=int(failed.sum()))
    out["center_MHz"] = {}
    out["width_MHz"] = {}
    for p in (0, 1):
        for f in (0, 1):
            key = f"pol{p}_frange{f}"
            out["center_MHz"][key] = stats(center[p, f], q[p][f"Resonance{f + 1}"], 1e3, good,
                                           outlier=CENTER_OUTLIER_MHZ)
            out["width_MHz"][key] = stats(width[p, f], q[p][f"Width{f + 1}"], 1e3, good)
    out["b111_remanent_uT_vs_B111ferro"] = stats(rem, b["B111ferro"] * G_TO_UT, 1.0, good,
                                                 outlier=B111_OUTLIER_UT)
    out["b111_induced_uT_vs_minus_B111para"] = stats(ind, -b["B111para"] * G_TO_UT, 1.0, good,
                                                     outlier=B111_OUTLIER_UT)
    Path(outp).write_text(json.dumps(out, indent=1))

    print(f"shape {H}x{W}, QDMlab {flag_key} {out['qdmlab_fitFailed']}")
    for grp in ("center_MHz", "width_MHz"):
        for k, s in out[grp].items():
            extra = (f"  outliers {s['outlier_fraction']:.4%}  inlier corr {s['corr_inliers']:.4f} "
                     f"inlier p99 {s['abs_p99_inliers']:.4f}") if "outlier_fraction" in s else ""
            print(f"{grp:10s} {k}: median diff {s['median_diff']:+.5f}  |diff| p50 {s['abs_p50']:.5f} "
                  f"p99 {s['abs_p99']:.5f}  corr {s['corr']:.4f}  (ref scatter {s['ref_robust_std']:.5f}){extra}")
    for k in ("b111_remanent_uT_vs_B111ferro", "b111_induced_uT_vs_minus_B111para"):
        s = out[k]
        print(f"{k}: median diff {s['median_diff']:+.4f} uT  |diff| p50 {s['abs_p50']:.4f}  corr {s['corr']:.4f}  "
              f"ref scatter {s['ref_robust_std']:.4f}  ours {s['ours_robust_std']:.4f}  outliers "
              f"{s['outlier_fraction']:.4%}  inlier corr {s['corr_inliers']:.4f}  inlier p99 {s['abs_p99_inliers']:.4f}")


if __name__ == "__main__":
    main()
