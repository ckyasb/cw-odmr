#!/usr/bin/env python
"""Reproduce the CW-ODMR live results from the raw TIFF frames.

Steps
  1. load all complete loops (numeric frame order, odd=signal / even=reference)
  2. whole-image cumulative contrast spectra after 1..L loops
  3. live-software Lorentz fit (argmin ±50 MHz window) -> peak / depth / FWHM
  4. compare with the 13 reference PNG annotation boxes (3 decimals)
  5. compare all 50 points per loop with markers digitized from the PNGs
  6. per-pixel (96x96) cumulative contrast spectra + per-pixel Lorentz fits
  7. self-consistency checks, figures, REPORT.md

Usage
  python reproduce.py --data RAW_DIR --out OUT_DIR --reference reference_from_png.json \
      [--digitized digitized_png.json] [--pixel-fit-loops last|all|none] [--workers N]
"""
from __future__ import annotations

import argparse
import json
import os
import platform
import socket
import sys
import time
from pathlib import Path

import numpy as np

import cw_core
import cw_fit
import cw_io
import cw_plot

ROUND_TOL = 0.0005 + 1e-9   # reference values are printed with 3 decimals


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--reference", required=True, help="reference_from_png.json (transcribed annotation boxes)")
    ap.add_argument("--digitized", help="digitized_png.json from digitize_png.py")
    ap.add_argument("--pixel-fit-loops", default="last", choices=["last", "all", "none"])
    ap.add_argument("--workers", type=int, default=None)
    args = ap.parse_args()

    out = Path(args.out)
    (out / "plots").mkdir(parents=True, exist_ok=True)
    t_start = time.perf_counter()
    timings = {}
    checks = []  # (name, passed: bool, detail)

    # 1. load -------------------------------------------------------------
    t = time.perf_counter()
    ds = cw_io.load_dataset(args.data)
    timings["load"] = time.perf_counter() - t
    L, NF, H, W = ds.frames.shape
    N = ds.n_points
    ref = json.load(open(args.reference))
    freqs = cw_core.frequencies(ref["freq_start_MHz"], ref["freq_stop_MHz"], ref["n_points"])
    assert N == ref["n_points"], (N, ref["n_points"])
    print(f"loaded loops {ds.loop_ids[0]}..{ds.loop_ids[-1]} ({L} loops) frames/loop={NF} frame={H}x{W}; "
          f"skipped={ds.skipped}")

    # 2. whole-image spectra -----------------------------------------------
    t = time.perf_counter()
    whole = cw_core.cumulative_whole_image(ds.frames)          # (L, N)
    timings["whole_image_spectra"] = time.perf_counter() - t
    hdr = "freq_MHz," + ",".join(f"loops_1_to_{lid}" for lid in ds.loop_ids)
    np.savetxt(out / "spectra_whole_image_cumulative.csv", np.column_stack([freqs, whole.T]),
               delimiter=",", header=hdr, comments="", fmt="%.8f")

    # 3./4. fits vs reference ---------------------------------------------
    t = time.perf_counter()
    fits = [cw_fit.fit_live(freqs, whole[k]) for k in range(L)]
    timings["whole_image_fits"] = time.perf_counter() - t
    rows = []
    worst = 0.0
    for k, lid in enumerate(ds.loop_ids):
        r = ref["loops"].get(str(lid))
        f = fits[k]
        row = dict(loop=lid, fit=f)
        if r:
            d = {q: f[q] - r[q] for q in ("peak_MHz", "depth_pct", "fwhm_MHz")}
            row.update(reference=r, diff=d)
            worst = max(worst, *map(abs, d.values()))
        rows.append(row)
    n_ref = sum("reference" in r for r in rows)
    n_exact = sum(round(r["fit"][q], 3) == round(r["reference"][q], 3)
                  for r in rows if "reference" in r for q in ("peak_MHz", "depth_pct", "fwhm_MHz"))
    checks.append(("fit triplets (peak, depth, FWHM) equal every reference PNG box when rounded to 3 decimals",
                   n_exact == 3 * len(ref["loops"]) and n_ref == len(ref["loops"]),
                   f"{n_exact}/{3 * len(ref['loops'])} values identical after rounding; "
                   f"worst unrounded |diff| = {worst:.5f} (rounding limit {ROUND_TOL:.4f})"))

    # fit is independent of the starting width guess
    alt = [cw_fit.fit_live(freqs, whole[k], p0_width=pw) for k in range(L) for pw in (4.0, 25.0)]
    base = [f for f in fits for _ in (0, 1)]
    dp0 = max(abs(a[q] - b[q]) for a, b in zip(alt, base) for q in ("peak_MHz", "depth_pct", "fwhm_MHz"))
    checks.append(("fit result independent of initial guess (p0 width 4/10/25 MHz)", dp0 < 1e-5,
                   f"max change {dp0:.2e}"))

    # contrast with the naive full-range fit (documents why the window matters)
    naive = [cw_fit.fit_live(freqs, whole[k], half_window=1e9) for k in range(L)]

    # 5. digitized PNG points ----------------------------------------------
    dig_summary = None
    if args.digitized:
        dig = json.load(open(args.digitized))
        per = []
        for k, lid in enumerate(ds.loop_ids):
            if str(lid) not in dig:
                continue
            d = np.array([p["contrast"] for p in dig[str(lid)]["points"]])
            res = d - whole[k]
            m = np.isfinite(res)
            m0 = m.copy()
            m0[0] = False
            per.append(dict(loop=lid, n_detected=int(m.sum()), max_abs_pts_2_50=float(np.nanmax(np.abs(res[m0]))),
                            rms_pts_2_50=float(np.sqrt(np.nanmean(res[m0] ** 2))),
                            pt1_png=float(d[0]), pt1_repro=float(whole[k, 0])))
        dig_summary = per
        worst_d = max(p["max_abs_pts_2_50"] for p in per)
        checks.append(("points 2..50 match markers digitized from every PNG",
                       worst_d < 0.0015,
                       f"{sum(p['n_detected'] for p in per)} markers detected; worst |diff| {worst_d:.5f} "
                       f"(digitizer resolution ~1px = {1/9000:.5f})"))
        cw_plot.overlay_digitized(out / "plots" / "digitized_vs_reproduced.png", freqs, whole, dig, ds.loop_ids)

    # 6. per-pixel ---------------------------------------------------------
    t = time.perf_counter()
    s_cum, r_cum, pix = cw_core.cumulative_per_pixel(ds.frames)   # (L, N, H, W)
    timings["per_pixel_spectra"] = time.perf_counter() - t
    np.save(out / "pixel_contrast_cumulative.npy", pix.astype(np.float32))
    np.save(out / "freqs_MHz.npy", freqs)
    # consistency: summing pixels must give back the whole-image spectrum exactly
    recon = s_cum.sum(axis=(2, 3)) / r_cum.sum(axis=(2, 3))
    dcons = float(np.abs(recon - whole).max())
    checks.append(("per-pixel sums reproduce whole-image spectra", dcons < 1e-12, f"max |diff| {dcons:.1e}"))
    del s_cum, r_cum

    pixel_fit_summary = {}
    loops_to_fit = {"last": [L - 1], "all": list(range(L)), "none": []}[args.pixel_fit_loops]
    for k in loops_to_fit:
        lid = ds.loop_ids[k]
        t = time.perf_counter()
        maps = cw_fit.fit_pixels(freqs, pix[k], workers=args.workers)
        dt = time.perf_counter() - t
        timings[f"per_pixel_fit_loop{lid}"] = dt
        np.savez_compressed(out / f"pixel_fit_loop{lid:03d}.npz", freqs=freqs, **maps)
        ok = maps["ok"]
        pixel_fit_summary[lid] = dict(
            seconds=dt, n_ok=int(ok.sum()), n_total=int(ok.size),
            **{f"median_{q}": float(np.nanmedian(np.where(ok, maps[q], np.nan)))
               for q in ("peak_MHz", "fwhm_MHz", "depth_pct", "offset")},
            **{f"p05_p95_{q}": [float(v) for v in np.nanpercentile(np.where(ok, maps[q], np.nan), [5, 95])]
               for q in ("peak_MHz", "fwhm_MHz", "depth_pct")})
        print(f"per-pixel fit loop {lid}: {ok.sum()}/{ok.size} ok in {dt:.1f}s")
        if k == L - 1:
            cw_plot.pixel_maps(out / "plots" / f"pixel_maps_loop{lid:03d}.png", maps, lid, fits[k])
            cw_plot.pixel_examples(out / "plots" / f"pixel_spectra_examples_loop{lid:03d}.png", freqs, pix[k],
                                   maps, [(10, 10), (48, 48), (48, 85), (85, 20)], lid)

    # 7. figures -----------------------------------------------------------
    t = time.perf_counter()
    ref_png_dir = Path(args.data)
    for k, lid in enumerate(ds.loop_ids):
        p = out / "plots" / f"CW_ODMR_repro_loop_{lid:03d}.png"
        cw_plot.live_style_spectrum(p, freqs, whole[k], fits[k], lid)
        orig = ref_png_dir / f"CW_ODMR_live_loop_{lid:03d}.png"
        if orig.exists() and lid in (ds.loop_ids[0], ds.loop_ids[-1]):
            cw_plot.side_by_side(out / "plots" / f"side_by_side_loop_{lid:03d}.png", orig, p, lid)
    timings["figures"] = time.perf_counter() - t
    timings["total"] = time.perf_counter() - t_start

    # outputs --------------------------------------------------------------
    env = dict(host=socket.gethostname(), python=sys.version.split()[0], platform=platform.platform(),
               numpy=np.__version__, cpu_count=os.cpu_count(),
               scipy=__import__("scipy").__version__, matplotlib=__import__("matplotlib").__version__)
    result = dict(env=env, loops=ds.loop_ids, skipped=ds.skipped, n_points=N, frame_shape=[H, W],
                  fit_method=dict(model="c - A*(w/2)^2/((f-f0)^2+(w/2)^2)",
                                  window=f"|f - f[argmin]| <= {cw_fit.HALF_WINDOW_MHZ} MHz",
                                  depth="100*A/c"),
                  whole_image=rows,
                  naive_full_range_fit=[dict(loop=lid, **{q: naive[k][q] for q in ("peak_MHz", "depth_pct", "fwhm_MHz")})
                                        for k, lid in enumerate(ds.loop_ids)],
                  digitized_comparison=dig_summary, pixel_fit=pixel_fit_summary,
                  checks=[dict(name=n, passed=bool(p), detail=d) for n, p, d in checks], timings_s=timings)
    (out / "results.json").write_text(json.dumps(result, indent=1, default=float))
    write_report(out / "REPORT.md", result)
    print()
    for n, p, d in checks:
        print(f"[{'PASS' if p else 'FAIL'}] {n}: {d}")
    print(f"timings: " + ", ".join(f"{k}={v:.2f}s" for k, v in timings.items()))
    return 0 if all(p for _, p, _ in checks) else 1


def write_report(path: Path, r: dict) -> None:
    L = []
    L.append("# CW ODMR reproduction report\n")
    e = r["env"]
    L.append(f"Host `{e['host']}`, Python {e['python']}, numpy {e['numpy']}, scipy {e['scipy']}, "
             f"{e['cpu_count']} CPUs.  Loops used: {r['loops'][0]}..{r['loops'][-1]}; skipped: {r['skipped']}.\n")
    L.append("## Checks\n")
    for c in r["checks"]:
        L.append(f"- **{'PASS' if c['passed'] else 'FAIL'}** {c['name']} — {c['detail']}")
    L.append("\n## Whole-image fit vs reference PNG annotation\n")
    L.append("| loop | peak ref | peak repro | depth ref % | depth repro % | FWHM ref | FWHM repro | max abs diff |")
    L.append("|---|---|---|---|---|---|---|---|")
    for row in r["whole_image"]:
        f, rf = row["fit"], row.get("reference", {})
        md = max(map(abs, row["diff"].values())) if "diff" in row else float("nan")
        L.append(f"| {row['loop']} | {rf.get('peak_MHz', float('nan')):.3f} | {f['peak_MHz']:.3f} | "
                 f"{rf.get('depth_pct', float('nan')):.3f} | {f['depth_pct']:.3f} | "
                 f"{rf.get('fwhm_MHz', float('nan')):.3f} | {f['fwhm_MHz']:.3f} | {md:.4f} |")
    L.append("\nFor contrast, a naive Lorentz fit over all 50 points (loop "
             f"{r['naive_full_range_fit'][-1]['loop']}) gives peak {r['naive_full_range_fit'][-1]['peak_MHz']:.3f}, "
             f"depth {r['naive_full_range_fit'][-1]['depth_pct']:.3f} %, FWHM {r['naive_full_range_fit'][-1]['fwhm_MHz']:.3f}"
             " MHz -> does NOT match; the ±50 MHz window around the minimum is required.\n")
    if r["digitized_comparison"]:
        L.append("## Data points vs markers digitized from the PNGs\n")
        L.append("| loop | markers found | max abs diff (pts 2-50) | rms | 2800 MHz point PNG | 2800 MHz repro |")
        L.append("|---|---|---|---|---|---|")
        for p in r["digitized_comparison"]:
            L.append(f"| {p['loop']} | {p['n_detected']}/50 | {p['max_abs_pts_2_50']:.5f} | {p['rms_pts_2_50']:.5f} | "
                     f"{p['pt1_png']:.5f} | {p['pt1_repro']:.5f} |")
        L.append("\nThe 2800 MHz point is listed separately: it lies outside the ±50 MHz fit window, so it does not "
                 "enter any printed fit value. In the loop-1 PNG it differs from the saved frames (Image1/Image2); "
                 "in loops 2-5 the marker is hidden under the annotation box (not digitized), and from loop 6 on it "
                 "agrees within digitizer precision.\n")
    if r["pixel_fit"]:
        L.append("## Per-pixel (96×96) fits\n")
        for lid, s in r["pixel_fit"].items():
            L.append(f"- loops 1..{lid}: {s['n_ok']}/{s['n_total']} pixels fitted in {s['seconds']:.1f} s; "
                     f"median peak {s['median_peak_MHz']:.3f} MHz (5–95 %: {s['p05_p95_peak_MHz'][0]:.2f}–"
                     f"{s['p05_p95_peak_MHz'][1]:.2f}), median FWHM {s['median_fwhm_MHz']:.3f} MHz, "
                     f"median depth {s['median_depth_pct']:.3f} %")
        L.append("")
    L.append("## Timings (s)\n")
    L.append(", ".join(f"{k}: {v:.2f}" for k, v in r["timings_s"].items()))
    path.write_text("\n".join(L) + "\n")


if __name__ == "__main__":
    sys.exit(main())
