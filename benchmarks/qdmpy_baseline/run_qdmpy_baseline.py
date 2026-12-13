#!/usr/bin/env python
"""Baseline: run UNMODIFIED casparvitch/qdmpy on the CW-ODMR data and time it.

Nothing in qdmpy is changed.  This script only
  1. converts the CW frames to qdmpy's "Py_Cryo_Widefield" (PyControl) raw format:
       <name>.npy           (2*N, H, W) float32, frames interleaved signal/reference,
                            summed over loops 1..L (= cumulative data after L loops)
       <name>.json          {"freq_list": [...]}
       <name>_metadata.json {"Measurement": {"ref_bool": true}, "Devices": {"camera": {"bin": [1, 1]}}}
  2. runs the standard qdmpy PL pipeline exactly as in examples/fit_backend_tests/*_odmr.py:
       initialize -> load_image_and_sweep -> reshape_dataset -> define_fit_model
       -> fit_roi_avg_pl -> get_pl_fit_result (per-pixel fit)
     with only the user options needed for this data (fit model + guesses/bounds).
  3. records stage timings and the fitted maps.

usage: python run_qdmpy_baseline.py --cw-raw RAW --cwodmr CWODMR_DIR --workdir DIR --backend scipyfit|cpufit|gpufit
                                    [--loops 13] [--tile 1] [--out result.json]
"""
from __future__ import annotations

import argparse
import json
import multiprocessing
import os
import sys
import time
from pathlib import Path

import numpy as np


def convert(raw, cwodmr_dir, workdir: Path, n_loops: int, tile: int) -> tuple[str, dict]:
    sys.path.insert(0, str(cwodmr_dir))
    import cw_core
    import cw_io
    ds = cw_io.load_dataset(raw)
    n_loops = min(n_loops, len(ds.loop_ids))
    img = ds.frames[:n_loops].astype(np.float64).sum(axis=0)          # (100, 96, 96)
    if tile > 1:
        img = np.tile(img, (1, tile, tile))
    assert img.max() < 2 ** 24, "float32 would not hold the summed counts exactly"
    freqs = cw_core.frequencies()
    name = f"cw_L{n_loops:03d}_x{tile}"
    workdir.mkdir(parents=True, exist_ok=True)
    np.save(workdir / f"{name}.npy", img.astype(np.float32))
    (workdir / f"{name}.json").write_text(json.dumps({"freq_list": [float(f) for f in freqs]}))
    (workdir / f"{name}_metadata.json").write_text(json.dumps(
        {"Measurement": {"ref_bool": True}, "Devices": {"camera": {"bin": [1, 1]}, "null": {}}}))
    return name, dict(n_loops=n_loops, shape=list(img.shape))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cw-raw", required=True)
    ap.add_argument("--cwodmr", required=True, help="path to cwodmr/ (only used for reading the TIFFs)")
    ap.add_argument("--workdir", required=True)
    ap.add_argument("--backend", required=True, choices=["scipyfit", "cpufit", "gpufit"])
    ap.add_argument("--loops", type=int, default=13)
    ap.add_argument("--tile", type=int, default=1)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    T = {}
    t0 = time.perf_counter()
    workdir = Path(a.workdir)
    name, info = convert(a.cw_raw, a.cwodmr, workdir, a.loops, a.tile)
    T["convert_to_qdmpy_format"] = time.perf_counter() - t0

    t = time.perf_counter()
    import qdmpy
    import qdmpy.pl
    T["import_qdmpy"] = time.perf_counter() - t

    options_dict = {
        "base_dir": str(workdir),
        "filepath": name,
        "system_name": "Py_Cryo_Widefield",
        "custom_output_dir_suffix": f"_{a.backend}",
        "pixel_size": 1e-6,                      # unknown; only affects scale bars
        "additional_bins": 0,
        "ROI": "Full",
        "single_pixel_check": [min(48, info["shape"][1] - 1), min(48, info["shape"][2] - 1)],
        "fit_backend": a.backend,
        "fit_backend_comparison": [a.backend],
        "fit_pl_pixels": True,
        "force_fit": True,
        "use_ROI_avg_fit_res_for_all_pixels": True,
        "scipyfit_show_progressbar": False,
        # model: constant + 1 Lorentzian (qdmpy: amp < 0 for a dip)
        "fit_functions": {"constant": 1, "lorentzian": 1},
        # guesses/bounds for this data (qdmpy defaults assume ~1 % contrast dips)
        "pos_guess": 2870, "pos_range": 25,
        "amp_guess": -0.15, "amp_bounds": [-0.5, -0.001],
        "fwhm_guess": 10, "fwhm_bounds": [1, 60],
        "constant_guess": 1.0, "constant_bounds": [0.9, 1.1],
        "save_fig_type": "png",
    }

    t = time.perf_counter()
    options, ref_options = qdmpy.initialize(options_dict=options_dict, ref_options_dir=None,
                                            set_mpl_rcparams=False)
    T["initialize"] = time.perf_counter() - t

    t = time.perf_counter()
    image, prelim_sweep_list = qdmpy.pl.load_image_and_sweep(options)
    T["load_image_and_sweep"] = time.perf_counter() - t

    t = time.perf_counter()
    (pl_image, pl_image_roi, sig, ref, sig_norm, single_pixel_pl, sweep_list, roi) = \
        qdmpy.pl.reshape_dataset(options, image, prelim_sweep_list)
    T["reshape_dataset"] = time.perf_counter() - t

    t = time.perf_counter()
    fit_model = qdmpy.pl.define_fit_model(options)
    T["define_fit_model"] = time.perf_counter() - t

    t = time.perf_counter()
    roi_results = qdmpy.pl.fit_roi_avg_pl(options, sig, ref, sweep_list, fit_model)
    T["fit_roi_avg_pl"] = time.perf_counter() - t
    wanted = next(r for r in roi_results if r.fit_backend == options["fit_backend"])

    t = time.perf_counter()
    pixel_fit_params, sigmas = qdmpy.pl.get_pl_fit_result(options, sig_norm, sweep_list, fit_model, wanted)
    T["get_pl_fit_result (per-pixel fit)"] = time.perf_counter() - t
    T["total"] = time.perf_counter() - t0

    # ---------------- collect -----------------
    keys = sorted(pixel_fit_params.keys())
    maps = {k: np.asarray(pixel_fit_params[k], dtype=np.float64) for k in keys}
    out_npz = Path(a.out).with_suffix(".npz")
    sig_maps = {f"sigma__{k}": np.asarray(v, dtype=np.float64) for k, v in sigmas.items()}
    np.savez_compressed(out_npz, sweep_list=np.asarray(sweep_list), **maps, **sig_maps)
    roi_params = dict(zip(fit_model.get_param_defn(), map(float, wanted.best_params))) \
        if hasattr(fit_model, "get_param_defn") else [float(v) for v in wanted.best_params]
    res = dict(
        backend=a.backend, data=info, name=name, n_sweep_points_used=len(sweep_list),
        sweep_first_last=[float(sweep_list[0]), float(sweep_list[-1])],
        threads=options.get("threads"), cpu_count=os.cpu_count(),
        qdmpy_version=qdmpy.__version__, fit_time_reported_by_qdmpy=options.get("fit_time_(s)"),
        roi_avg_fit=roi_params, timings_s=T, param_maps=keys, maps_file=str(out_npz),
        pixel_summary={k: dict(median=float(np.nanmedian(v)), p05=float(np.nanpercentile(v, 5)),
                               p95=float(np.nanpercentile(v, 95)), n_nan=int(np.isnan(v).sum()))
                       for k, v in maps.items()},
    )
    Path(a.out).write_text(json.dumps(res, indent=1, default=str))
    print(json.dumps(dict(backend=a.backend, shape=info["shape"], timings_s=T,
                          fit_time_reported_by_qdmpy=res["fit_time_reported_by_qdmpy"],
                          threads=res["threads"], n_points=len(sweep_list)), indent=1))


if __name__ == "__main__":
    multiprocessing.freeze_support()
    main()
