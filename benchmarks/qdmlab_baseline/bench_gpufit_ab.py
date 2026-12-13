#!/usr/bin/env python
"""A/B: original vs modified libGpufit.so on identical device inputs (real data, both ranges).

usage: bench_gpufit_ab.py DATA NEW_LIB [--old-lib LIB] [--estimators MLE LSE] [--repeat 2] [--out JSON]

Inputs are produced once by the GPU pipeline's own read/preprocess/guess stages (qdmpy.gpu),
then each library fits them through gpufit_constrained_cuda_interface. Results must be
bitwise identical; times are the Gpufit call only (synchronized).
"""
import argparse
import ctypes
import json
import time

import numpy as np
import pygpufit.gpufit as gf
import torch

from qdmpy.fitting.backends import ESTIMATOR_ID, FitBackendOptions
from qdmpy.fitting.constraints import constraint_type_indices, constraints_to_array
from qdmpy.fitting.manager import FitManager
from qdmpy.gpu.guess import guess_model, guess_parameters
from qdmpy.gpu.matio import load_run_files
from qdmpy.gpu.preprocess import preprocess


def bind(lib: ctypes.CDLL) -> ctypes.CDLL:
    fn = lib.gpufit_constrained_cuda_interface
    sz, vp, ci, cf = ctypes.c_size_t, ctypes.c_void_p, ctypes.c_int, ctypes.c_float
    fn.argtypes = [sz, sz, vp, vp, ci, cf, ci, vp, vp, vp, ci, sz, vp, vp, vp, vp, vp]
    fn.restype = ci
    lib.gpufit_get_last_error.restype = ctypes.c_char_p
    return lib


def run(lib, data, freq, init, cons, types, model_id, opts):
    n, n_points = data.shape
    params = init.clone()
    states = torch.empty(n, dtype=torch.int32, device=data.device)
    chi2 = torch.empty(n, dtype=torch.float32, device=data.device)
    iters = torch.empty(n, dtype=torch.int32, device=data.device)
    to_fit = np.ones(init.shape[1], dtype=np.int32)
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    status = lib.gpufit_constrained_cuda_interface(
        n, n_points, data.data_ptr(), None, model_id, opts.tolerance, opts.max_number_iterations,
        to_fit.ctypes.data, cons.data_ptr(), types.ctypes.data, ESTIMATOR_ID[opts.estimator],
        freq.numel() * 4, freq.data_ptr(), params.data_ptr(), states.data_ptr(), chi2.data_ptr(),
        iters.data_ptr())
    torch.cuda.synchronize()
    dt = time.perf_counter() - t0
    if status != 0:
        raise RuntimeError(lib.gpufit_get_last_error().decode())
    return dt, params, states, chi2, iters


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("data")
    ap.add_argument("new_lib")
    ap.add_argument("--estimators", nargs="+", default=["MLE", "LSE"])
    ap.add_argument("--repeat", type=int, default=2)
    ap.add_argument("--out")
    ap.add_argument("--libs", nargs="+", default=["original", "modified"])
    ap.add_argument("--old-lib", help="library to compare against (default: pyGpufit's own)")
    a = ap.parse_args()
    libs = {"original": bind(ctypes.CDLL(a.old_lib) if a.old_lib else gf.lib),
            "modified": bind(ctypes.CDLL(a.new_lib))}
    libs = {k: v for k, v in libs.items() if k in a.libs}

    stack = load_run_files(a.data)
    data = preprocess(stack.data, bin_factor=1, normalize=True, fluorescence_correction_factor=0.2)
    n_pol, n_frange, h, w, n_freq = data.shape
    flat = data.reshape(n_pol, n_frange, h * w, n_freq)
    model = guess_model(flat)
    freq64 = torch.as_tensor(stack.freq_ghz, dtype=torch.float64, device="cuda")
    manager = FitManager(model_name=model.name, backend="gpufit")
    report = {}
    for r in range(n_frange):
        x = flat[:, r]
        init = guess_parameters(model, x, freq64[r]).reshape(-1, model.n_parameters).contiguous()
        d32 = x.reshape(-1, n_freq).to(torch.float32).contiguous()
        f32 = freq64[r].to(torch.float32).contiguous()
        c = manager._effective_constraints_for_range(manager.constraints, stack.freq_ghz[r])
        row = constraints_to_array(c, 1, model.parameter_names)[0]
        cons = torch.as_tensor(row, dtype=torch.float32, device="cuda").expand(len(d32), -1).contiguous()
        types = constraint_type_indices(c, model.parameter_names)
        for est in a.estimators:
            opts = FitBackendOptions(estimator=est)
            out = {}
            for name, lib in libs.items():
                runs = [run(lib, d32, f32, init, cons, types, model.model_id, opts) for _ in range(a.repeat)]
                out[name] = runs[-1][1:]
                report.setdefault(f"range{r}_{est}", {})[f"{name}_s"] = [round(x[0], 4) for x in runs]
            rep = report[f"range{r}_{est}"]
            o = next(iter(out.values()))
            if len(out) == 2:
                m = out["modified"]
                rep["bitwise_equal"] = {k: bool(torch.equal(x, y)) for k, x, y in
                                        zip(("params", "states", "chi2", "iters"), out["original"], m)}
            rep.update(max_iterations=int(o[3].max()),
                       states=dict(zip(*[v.tolist() for v in torch.unique(o[1], return_counts=True)])))
            print(f"range {r} {est}: {rep}", flush=True)
    if a.out:
        with open(a.out, "w") as f:
            json.dump(report, f, indent=1)


if __name__ == "__main__":
    main()
