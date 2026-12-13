#!/usr/bin/env python
"""Baseline: run UNMODIFIED qdmpy-core (MikeVolk/qdmpy-core e36838d) on QDMlab-format data.

Times the three user-facing stages separately and saves every fitted parameter.

usage:
  run_qdmpycore_baseline.py DATA_FOLDER OUT_DIR --bin 4 --backend gpufit|torch|scipy
                            --config default|qdmlab [--profile] [--tag NAME]

--config default : qdmpy.load()/fit_odmr() library defaults (fluorescence_correction 0.2,
                   MLE, tolerance 1e-10, 1000 iterations)
--config lse     : library defaults with estimator LSE (what the scipy and torch backends always use)
--config qdmlab  : the values QDMlab GPU_fit/fit_resonance uses (globalFraction 0.5 default,
                   EstimatorID.MLE, tolerance 1e-13, 1000 iterations) so the output can be
                   compared with the QDMlab results shipped in the dataset
"""
import argparse
import cProfile
import io
import json
import os
import platform
import pstats
import time
from pathlib import Path

import numpy as np
import qdmpy

QDMLAB_GLOBAL_FRACTION = 0.5
QDMLAB_TOLERANCE = 1e-13
QDMLAB_MAX_ITER = 1000


def build_settings(config):
    if config == "default":
        return None, 0.2
    if config == "lse":   # library defaults, but least squares like the scipy/torch backends
        s = qdmpy.get_settings().model_copy(deep=True)
        s.fit.estimator = "LSE"
        return s, 0.2
    s = qdmpy.get_settings().model_copy(deep=True)
    s.fit.estimator = "MLE"
    s.fit.tolerance = QDMLAB_TOLERANCE
    s.fit.max_number_iterations = QDMLAB_MAX_ITER
    return s, QDMLAB_GLOBAL_FRACTION


_POOL_ARGS = None   # set in the parent right before fork; workers read it via copy-on-write


def _fit_span(span):
    from qdmpy.fitting.backends import ScipyBackend
    s, e = span
    model, freq, data, initial, lower, upper, options = _POOL_ARGS
    return s, ScipyBackend._ORIG_FIT_ALL(model, freq, data[s:e], initial=initial[s:e], lower=lower[s:e],
                                         upper=upper[s:e], options=options)


def use_multiprocess_scipy(n_workers, chunk=4096):
    """Run qdmpy-core's own ScipyBackend._fit_all_pixels on pixel chunks in n_workers forked processes.

    The library code is untouched: each worker calls the original per-pixel loop on its slice, with the
    same per-pixel inputs, so the output must equal the serial run exactly. Load balancing is dynamic
    (small chunks, imap_unordered) because mis-fit patches take more iterations.
    """
    import multiprocessing as mp
    from qdmpy.fitting.backends import ScipyBackend

    ScipyBackend._ORIG_FIT_ALL = ScipyBackend._fit_all_pixels

    def fit_all(model, freq_ghz, data, *, initial, lower, upper, options):
        global _POOL_ARGS
        _POOL_ARGS = (model, freq_ghz, data, initial, lower, upper, options)
        n, n_params = initial.shape
        out = (np.empty((n, n_params), np.float32), np.empty(n, np.int32), np.empty(n, np.float32),
               np.empty(n, np.int32))
        spans = [(s, min(s + chunk, n)) for s in range(0, n, chunk)]
        with mp.get_context("fork").Pool(n_workers) as pool:
            for s, res in pool.imap_unordered(_fit_span, spans):
                for o, r in zip(out, res):
                    o[s:s + len(r)] = r
        _POOL_ARGS = None
        return out

    ScipyBackend._fit_all_pixels = staticmethod(fit_all)


def cpu_model():
    try:
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            if line.startswith("model name"):
                return line.split(":", 1)[1].strip()
    except Exception:
        return None


def gpu_name():
    try:
        import torch
        return torch.cuda.get_device_name(0) if torch.cuda.is_available() else None
    except Exception:
        return None


def torch_threads():
    try:
        import torch
        return torch.get_num_threads()
    except Exception:
        return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("data")
    ap.add_argument("out")
    ap.add_argument("--bin", type=int, default=4)
    ap.add_argument("--backend", default="gpufit", choices=["gpufit", "torch", "scipy"])
    ap.add_argument("--config", default="qdmlab", choices=["default", "qdmlab", "lse"])
    ap.add_argument("--profile", nargs="?", const="fit", default="none", choices=["none", "fit", "all"],
                    help="cProfile the fit stage ('fit', also the bare flag) or the whole pipeline ('all')")
    ap.add_argument("--bz", action="store_true",
                    help="also reconstruct Bx/By/Bz from B111 remanent (result.magnetic_map) and time it")
    ap.add_argument("--pixel-spacing", type=float, default=None,
                    help="metres per (unbinned) pixel; qdmpy.load default is 4e-6. QDMlab's Bz_uc0.mat for this "
                         "dataset records step=4.7e-6 at 4x4 binning -> 1.175e-6 per camera pixel")
    ap.add_argument("--workers", type=int, default=1,
                    help="scipy backend only: split pixels over N forked processes, each running the library's "
                         "unmodified per-pixel loop (the library itself has no parallel option)")
    ap.add_argument("--threads", type=int, default=None,
                    help="torch intra-op threads (torch.set_num_threads); default = torch's own default")
    ap.add_argument("--tag", default=None)
    a = ap.parse_args()
    if a.workers > 1:
        if a.backend != "scipy":
            ap.error("--workers only applies to --backend scipy")
        use_multiprocess_scipy(a.workers)
    if a.threads is not None:
        import torch
        torch.set_num_threads(a.threads)

    tag = a.tag or f"bin{a.bin}_{a.backend}_{a.config}"
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    settings, fc = build_settings(a.config)
    load_kw = {}
    if a.pixel_spacing is not None:
        load_kw["pixel_spacing"] = a.pixel_spacing * a.bin

    prof = cProfile.Profile() if a.profile != "none" else None
    t = {}
    if a.profile == "all":
        prof.enable()
    t0 = time.perf_counter()
    meas = qdmpy.load(a.data, bin_factor=a.bin, fluorescence_correction=fc,
                      output_directory=str(out / "qdmpy_output"), **load_kw)
    t["load_and_preprocess_s"] = time.perf_counter() - t0

    t0 = time.perf_counter()
    if a.profile == "fit":
        prof.enable()
    res = meas.fit_odmr(settings=settings, backend=a.backend)
    if a.profile == "fit":
        prof.disable()
    t["fit_odmr_s"] = time.perf_counter() - t0

    t0 = time.perf_counter()
    rem = np.asarray(res.b111_remanent)
    ind = np.asarray(res.b111_induced)
    t["b111_s"] = time.perf_counter() - t0
    extra = {}
    if a.bz:
        t0 = time.perf_counter()
        mm = res.magnetic_map
        extra = dict(bz=np.asarray(mm.bz.values, np.float32), bx=np.asarray(mm.bx.values, np.float32),
                     by=np.asarray(mm.by.values, np.float32))
        t["magnetic_map_s"] = time.perf_counter() - t0
    if a.profile == "all":
        prof.disable()
    t["total_s"] = sum(t.values())

    states = np.asarray(res.fit_states)
    params = {k: np.asarray(v) for k, v in res.parameters.items()}
    np.savez_compressed(out / f"{tag}.npz", b111_remanent=rem, b111_induced=ind,
                        pixel_spacing=np.float64(res.pixel_spacing), **extra,
                        **{f"p_{k}": v for k, v in params.items()})
    h, w = res.scan_dimensions
    info = dict(
        tag=tag, data=str(a.data), bin=a.bin, backend=a.backend, config=a.config,
        fluorescence_correction=fc,
        fit_settings=(settings.fit.model_dump() if settings else qdmpy.get_settings().fit.model_dump()),
        model=res.model_name, scan_dimensions=[int(h), int(w)], pixel_spacing_m=float(res.pixel_spacing),
        profile=a.profile, torch_threads=torch_threads(), scipy_workers=a.workers,
        cpu=cpu_model(), n_logical_cpus=os.cpu_count(),
        n_spectra=int(states.size), param_shapes={k: list(v.shape) for k, v in params.items()},
        fit_state_counts={int(k): int(v) for k, v in zip(*np.unique(states, return_counts=True))},
        timings=t, spectra_per_s_fit=float(states.size / t["fit_odmr_s"]),
        versions=dict(qdmpy=qdmpy.__version__, numpy=np.__version__, python=platform.python_version()),
        gpu=gpu_name(), host=platform.node(),
    )
    if prof:
        s = io.StringIO()
        pstats.Stats(prof, stream=s).sort_stats("cumulative").print_stats(40)
        (out / f"{tag}.profile_cumulative.txt").write_text(s.getvalue())
        s = io.StringIO()
        pstats.Stats(prof, stream=s).sort_stats("tottime").print_stats(30)
        (out / f"{tag}.profile_tottime.txt").write_text(s.getvalue())
        prof.dump_stats(out / f"{tag}.prof")
    (out / f"{tag}.json").write_text(json.dumps(info, indent=1, default=str))
    print(json.dumps({k: info[k] for k in ("tag", "scan_dimensions", "n_spectra", "fit_state_counts",
                                            "timings", "spectra_per_s_fit")}, indent=1))


if __name__ == "__main__":
    main()
