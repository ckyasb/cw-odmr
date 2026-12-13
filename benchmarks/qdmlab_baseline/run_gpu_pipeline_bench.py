#!/usr/bin/env python
"""Benchmark the GPU-resident pipeline (qdmpy-core branch feature/gpu-resident-pipeline, QEP-075).

Writes {tag}.npz / {tag}.json in the same layout as run_qdmpycore_baseline.py so the same
comparison and figure scripts read both. Each call is a fresh process; the pipeline runs
--repeat times in it: run 1 is "cold" (CUDA context, nvCOMP and Gpufit library loading
included, like a user's first call), later runs are "warm".

usage: run_gpu_pipeline_bench.py DATA OUT --config default|lse --pixel-spacing M --tag NAME
"""
import argparse
import hashlib
import json
import platform
import time
from pathlib import Path

import numpy as np
import torch

import qdmpy
from qdmpy.gpu.pipeline import LoadRequest, run_gpu_pipeline


def legacy_keys(s: dict) -> dict:
    """Map stage timings onto run_qdmpycore_baseline.py's coarser keys."""
    load = s["read"] + s["preprocess"] + s.get("wait_images", 0.0)
    fit = s["model_detection"] + s["guess"] + s["backend_fit"] + s["fit_other"] + s["assemble"]
    return {"load_and_preprocess_s": load, "fit_odmr_s": fit, "b111_s": s["b111"],
            "magnetic_map_s": s.get("bxyz", 0.0), "total_s": s["total"]}


def gpufit_library() -> dict:
    import pygpufit.gpufit as gf

    path = gf.lib._name
    return {"path": path, "md5": hashlib.md5(Path(path).read_bytes()).hexdigest()}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("data")
    ap.add_argument("out")
    ap.add_argument("--config", default="default", choices=["default", "lse"])
    ap.add_argument("--pixel-spacing", type=float, default=1.175e-6)
    ap.add_argument("--repeat", type=int, default=3)
    ap.add_argument("--tag", required=True)
    a = ap.parse_args()
    out_dir = Path(a.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    settings = qdmpy.get_settings().model_copy(deep=True)
    if a.config == "lse":
        settings.fit.estimator = "LSE"

    runs = []
    for _ in range(a.repeat):
        t0 = time.perf_counter()
        load = LoadRequest(bin_factor=1, fluorescence_correction=0.2, pixel_spacing=a.pixel_spacing)
        res = run_gpu_pipeline(a.data, load=load, settings=settings)
        wall = time.perf_counter() - t0
        runs.append({**res.timings, "wall": wall})
        result = res.result
        del res
        torch.cuda.empty_cache()

    mm = result.magnetic_map
    params = {k: np.asarray(v) for k, v in result.parameters.items()}
    np.savez_compressed(
        out_dir / f"{a.tag}.npz", b111_remanent=result.b111_remanent,
        b111_induced=result.b111_induced, pixel_spacing=np.float64(result.pixel_spacing),
        bz=np.asarray(mm.bz.values, np.float32), bx=np.asarray(mm.bx.values, np.float32),
        by=np.asarray(mm.by.values, np.float32), **{f"p_{k}": v for k, v in params.items()})
    states = params["states"]
    info = {
        "tag": a.tag, "data": a.data, "bin": 1, "backend": "gpufit", "pipeline": "gpu_resident",
        "config": a.config, "fluorescence_correction": 0.2,
        "fit_settings": settings.fit.model_dump(), "model": result.model_name,
        "scan_dimensions": list(result.scan_dimensions), "pixel_spacing_m": result.pixel_spacing,
        "n_spectra": int(states.size),
        "fit_state_counts": {int(k): int(v) for k, v in zip(*np.unique(states, return_counts=True))},
        "stage_timings_cold": runs[0], "stage_timings_warm": runs[1:],
        "timings": legacy_keys(runs[0]),
        "versions": {"qdmpy": qdmpy.__version__, "torch": torch.__version__,
                     "python": platform.python_version()},
        "gpu": torch.cuda.get_device_name(0), "host": platform.node(),
        "gpufit_library": gpufit_library(),
    }
    (out_dir / f"{a.tag}.json").write_text(json.dumps(info, indent=1, default=str))
    print(json.dumps({"tag": a.tag, "cold": runs[0], "warm": runs[1:],
                      "states": info["fit_state_counts"]}, indent=1))


if __name__ == "__main__":
    main()
