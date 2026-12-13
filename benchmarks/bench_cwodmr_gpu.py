import ctypes
import json
import os
import subprocess
import sys
import time
from ctypes import POINTER, c_char, c_float, c_int, c_size_t, c_void_p, cdll
from pathlib import Path

import cupy as cp
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "cwodmr"))
sys.path.insert(0, str(REPO_ROOT / "cwodmr/gpu_kernels"))
import cw_core
import cw_fit
import cw_io
import cw_kernels

RAW_DIR = Path(os.environ.get("CW_RAW_DIR", str(REPO_ROOT / "raw")))
OUT_JSON = Path(os.environ.get("CW_OUT_JSON", str(REPO_ROOT / "results/cwodmr_gpu_speedup.json")))

LIB_STOCK = os.environ.get("GPUFIT_STOCK_LIB", "libGpufit.so")
LIB_ACTIVE = os.environ.get("GPUFIT_ACTIVE_LIB", str(REPO_ROOT / "gpufit/build/Gpufit/libGpufit.so"))

ESRSINGLE = 17
EST_LSE = 0
EST_MLE = 1


def make_gpufit_runners(so_path):
    lib = cdll.LoadLibrary(so_path)
    lib.gpufit_get_last_error.restype = ctypes.c_char_p

    fn_host = lib.gpufit
    fn_host.restype = c_int
    fn_host.argtypes = [
        c_size_t, c_size_t, POINTER(c_float), POINTER(c_float), c_int,
        POINTER(c_float), c_float, c_int, POINTER(c_int), c_int,
        c_size_t, POINTER(c_char),
        POINTER(c_float), POINTER(c_int), POINTER(c_float), POINTER(c_int),
    ]

    # Exact 17-arg signature from qdmpy/gpu/fit.py & bench_gpufit_ab.py
    fn_dev = lib.gpufit_constrained_cuda_interface
    fn_dev.restype = c_int
    fn_dev.argtypes = [
        c_size_t, c_size_t, c_void_p, c_void_p, c_int,
        c_float, c_int, c_void_p, c_void_p, c_void_p, c_int,
        c_size_t, c_void_p,
        c_void_p, c_void_p, c_void_p, c_void_p,
    ]

    def run_host(data_f32, x_f32, init_p_f32, estimator_id=EST_LSE, tol=1e-5, max_iter=200, repeats=5, warmup=1):
        data = np.ascontiguousarray(data_f32, dtype=np.float32)
        init_p = np.ascontiguousarray(init_p_f32, dtype=np.float32)
        ui = np.ascontiguousarray(x_f32, dtype=np.float32)
        n_fits, n_points = data.shape
        p_to_fit = np.ones(init_p.shape[1], dtype=np.int32)
        out_p = np.empty_like(init_p)
        states = np.empty(n_fits, dtype=np.int32)
        chi2 = np.empty(n_fits, dtype=np.float32)
        niters = np.empty(n_fits, dtype=np.int32)

        def once():
            st = fn_host(
                n_fits, n_points,
                data.ctypes.data_as(POINTER(c_float)), None, ESRSINGLE,
                init_p.ctypes.data_as(POINTER(c_float)), c_float(tol), c_int(max_iter),
                p_to_fit.ctypes.data_as(POINTER(c_int)), c_int(estimator_id),
                c_size_t(ui.nbytes), ui.ctypes.data_as(POINTER(c_char)),
                out_p.ctypes.data_as(POINTER(c_float)), states.ctypes.data_as(POINTER(c_int)),
                chi2.ctypes.data_as(POINTER(c_float)), niters.ctypes.data_as(POINTER(c_int)),
            )
            if st != 0:
                raise RuntimeError(f"gpufit host failed: {lib.gpufit_get_last_error().decode()}")

        for _ in range(warmup):
            once()
        ts = []
        for _ in range(repeats):
            t0 = time.perf_counter()
            once()
            ts.append(time.perf_counter() - t0)
        return out_p.copy(), states.copy(), chi2.copy(), niters.copy(), ts

    def run_dev(data_f32, x_f32, init_p_f32, estimator_id=EST_LSE, tol=1e-5, max_iter=200, repeats=5, warmup=1):
        d_data = cp.asarray(np.ascontiguousarray(data_f32, dtype=np.float32))
        d_init = cp.asarray(np.ascontiguousarray(init_p_f32, dtype=np.float32))
        d_ui = cp.asarray(np.ascontiguousarray(x_f32, dtype=np.float32))
        n_fits, n_points = d_data.shape
        n_params = d_init.shape[1]
        p_to_fit = np.ones(n_params, dtype=np.int32)
        c_types = np.zeros(n_params, dtype=np.int32)  # FREE = 0
        d_cons = cp.zeros((n_fits, 2 * n_params), dtype=cp.float32)
        d_params = cp.empty_like(d_init)
        d_states = cp.empty(n_fits, dtype=cp.int32)
        d_chi2 = cp.empty(n_fits, dtype=cp.float32)
        d_niters = cp.empty(n_fits, dtype=cp.int32)
        cp.cuda.Device().synchronize()

        def once():
            d_params[:] = d_init
            cp.cuda.Device().synchronize()
            t0 = time.perf_counter()
            st = fn_dev(
                n_fits, n_points,
                c_void_p(d_data.data.ptr), None, ESRSINGLE,
                c_float(tol), c_int(max_iter),
                c_void_p(p_to_fit.ctypes.data),
                c_void_p(d_cons.data.ptr),
                c_void_p(c_types.ctypes.data),
                c_int(estimator_id),
                c_size_t(d_ui.nbytes), c_void_p(d_ui.data.ptr),
                c_void_p(d_params.data.ptr), c_void_p(d_states.data.ptr),
                c_void_p(d_chi2.data.ptr), c_void_p(d_niters.data.ptr),
            )
            cp.cuda.Device().synchronize()
            dt = time.perf_counter() - t0
            if st != 0:
                raise RuntimeError(f"gpufit dev failed: {lib.gpufit_get_last_error().decode()}")
            return dt

        for _ in range(warmup):
            once()
        ts = [once() for _ in range(repeats)]
        return cp.asnumpy(d_params), cp.asnumpy(d_states), cp.asnumpy(d_chi2), cp.asnumpy(d_niters), ts

    return run_host, run_dev


def prep_esrsingle_inputs(freqs, spectra_NP, half_window=None):
    if half_window is not None:
        fm_global = freqs[int(np.argmin(np.nanmean(spectra_NP, axis=1)))]
        sel = np.abs(freqs - fm_global) <= half_window
        freqs_use = freqs[sel]
        Y = spectra_NP[sel]
    else:
        freqs_use = freqs
        Y = spectra_NP
    f_ref = float(0.5 * (freqs_use[0] + freqs_use[-1]))
    x_rel = (freqs_use - f_ref).astype(np.float32)
    data = np.ascontiguousarray(Y.T, dtype=np.float32)
    P = data.shape[0]
    imin = np.argmin(data, axis=1)
    p0 = np.empty((P, 4), dtype=np.float32)
    p0[:, 0] = x_rel[imin]
    p0[:, 1] = 5.0
    p0[:, 2] = np.max(data, axis=1) - np.min(data, axis=1)
    p0[:, 3] = np.median(data, axis=1) - 1.0
    return data, x_rel, p0, f_ref


def main():
    os.environ["OMP_NUM_THREADS"] = "1"
    cpu_name = subprocess.check_output("lscpu | grep 'Model name' | head -n1", shell=True, text=True).strip()
    gpu_name = subprocess.check_output("nvidia-smi --query-gpu=name,memory.total --format=csv,noheader | head -n1", shell=True, text=True).strip()
    ncpu = os.cpu_count()
    print(f"Hardware: {cpu_name} ({ncpu} threads) | GPU: {gpu_name}", flush=True)

    # 1. Load teacher dataset (13 loops x 100 TIFFs = 1300 TIFFs, 96x96)
    t_loads = []
    for _ in range(3):
        t0 = time.perf_counter()
        ds = cw_io.load_dataset(RAW_DIR)
        t_loads.append(time.perf_counter() - t0)
    freqs = cw_core.frequencies()
    t_cont = []
    for _ in range(3):
        t0 = time.perf_counter()
        _, _, pix_all = cw_core.cumulative_per_pixel(ds.frames)
        t_cont.append(time.perf_counter() - t0)

    n_loops, N, H, W = pix_all.shape
    cube13 = pix_all[-1]
    print(f"Teacher data: {n_loops} loops x {2*N} frames ({H}x{W}): load={min(t_loads):.3f}s, cumulative_contrast={min(t_cont):.3f}s", flush=True)

    results = {
        "hardware": {"cpu": cpu_name, "cpu_threads": ncpu, "gpu": gpu_name},
        "dataset": {"loops": n_loops, "n_points": N, "H": H, "W": W, "pixels_per_loop": H * W, "total_13loops_spectra": n_loops * H * W},
        "io_and_contrast_s": {"load_1300_tiffs_best": min(t_loads), "load_1300_tiffs_all": t_loads, "cumulative_contrast_13loops_best": min(t_cont)},
    }

    # 2. CPU SciPy baselines (exact live-software ±50 MHz)
    print("\n--- CPU SciPy (exact live-software ±50 MHz) ---", flush=True)
    t0 = time.perf_counter()
    ref_maps = cw_fit.fit_pixels(freqs, cube13, workers=1)
    t_sp1 = time.perf_counter() - t0
    print(f"  SciPy 1-core   loop13 (96x96): {t_sp1:.4f} s ({H*W/t_sp1:,.0f} px/s)", flush=True)

    t_sp32 = []
    for _ in range(3):
        t0 = time.perf_counter()
        cw_fit.fit_pixels(freqs, cube13, workers=32)
        t_sp32.append(time.perf_counter() - t0)
    print(f"  SciPy 32-core  loop13 (96x96): {min(t_sp32):.4f} s ({H*W/min(t_sp32):,.0f} px/s)", flush=True)

    t0 = time.perf_counter()
    for l in range(n_loops):
        cw_fit.fit_pixels(freqs, pix_all[l], workers=32)
    t_sp32_13 = time.perf_counter() - t0
    print(f"  SciPy 32-core  all13loops (119,808 px): {t_sp32_13:.4f} s", flush=True)

    results["cpu_scipy"] = {
        "scipy_1core_loop13_s": t_sp1,
        "scipy_32core_loop13_s": min(t_sp32),
        "scipy_32core_13loops_s": t_sp32_13,
        "scipy_1core_13loops_est_s": t_sp1 * n_loops,
    }

    # 3. cw_kernels: Numba (104-thr CPU) & CUDA (A100 80GB, exact ±50 MHz)
    print("\n--- cw_kernels: Numba (104-thr CPU) & CUDA (A100 80GB, exact ±50 MHz) ---", flush=True)
    center = 0.5 * (freqs[0] + freqs[-1])
    x_c = freqs - center
    _ = cw_kernels.fit_numba(x_c, cube13.reshape(N, -1))
    _ = cw_kernels.fit_cuda(x_c, cube13.reshape(N, -1), dtype=np.float64)
    _ = cw_kernels.fit_cuda(x_c, cube13.reshape(N, -1), dtype=np.float32)
    cp.cuda.Device().synchronize()

    shapes = [
        ("loop13_96x96", cube13.reshape(N, -1)),
        ("all13loops_119808", pix_all.transpose(1, 0, 2, 3).reshape(N, -1)),
        ("tile4_384x384", np.tile(cube13, (1, 4, 4)).reshape(N, -1)),
        ("tile8_768x768", np.tile(cube13, (1, 8, 8)).reshape(N, -1)),
        ("qdm_1200x1920", np.tile(cube13, (1, 13, 20))[:, :1200, :1920].reshape(N, -1)),
    ]
    cw_res = {}
    for label, Y_NP in shapes:
        P = Y_NP.shape[1]
        cw_res[label] = {"pixels": P}
        ts_nb = []
        for _ in range(3):
            t0 = time.perf_counter()
            out_nb = cw_kernels.fit_numba(x_c, Y_NP)
            ts_nb.append(time.perf_counter() - t0)
        cw_res[label]["numba_cpu_f64_s"] = min(ts_nb)

        for dt_name, dt in [("cuda_f64", np.float64), ("cuda_f32", np.float32)]:
            Y_host = np.ascontiguousarray(Y_NP, dtype=dt)
            Y_dev = cp.asarray(Y_host)
            cp.cuda.Device().synchronize()
            ts_k, ts_tot = [], []
            for _ in range(5):
                t0 = time.perf_counter()
                out_d = cw_kernels.fit_cuda(x_c, Y_dev, dtype=dt)
                cp.cuda.Device().synchronize()
                ts_k.append(time.perf_counter() - t0)
            for _ in range(5):
                t0 = time.perf_counter()
                out_d = cw_kernels.fit_cuda(x_c, Y_host, dtype=dt)
                out_h = cp.asnumpy(out_d)
                cp.cuda.Device().synchronize()
                ts_tot.append(time.perf_counter() - t0)
            peak = out_h[:, 2] + center
            fwhm = np.abs(out_h[:, 3])
            depth = 100.0 * out_h[:, 1] / out_h[:, 0]
            acc = {}
            if label == "loop13_96x96":
                acc = {
                    "max_abs_dpeak_MHz": float(np.nanmax(np.abs(peak.reshape(H, W) - ref_maps["peak_MHz"]))),
                    "max_abs_dfwhm_MHz": float(np.nanmax(np.abs(fwhm.reshape(H, W) - ref_maps["fwhm_MHz"]))),
                    "max_abs_ddepth_pct": float(np.nanmax(np.abs(depth.reshape(H, W) - ref_maps["depth_pct"]))),
                }
            cw_res[label][dt_name] = {
                "kernel_s": min(ts_k), "total_s": min(ts_tot),
                "n_ok": int(np.sum((out_h[:, 6] > 0) & np.isfinite(peak))),
                "iter_median": float(np.median(out_h[:, 5])),
                **acc,
            }
        nb_ms = cw_res[label]["numba_cpu_f64_s"] * 1e3
        f64_k = cw_res[label]["cuda_f64"]["kernel_s"] * 1e3
        f64_t = cw_res[label]["cuda_f64"]["total_s"] * 1e3
        f32_k = cw_res[label]["cuda_f32"]["kernel_s"] * 1e3
        f32_t = cw_res[label]["cuda_f32"]["total_s"] * 1e3
        print(f"  {label:18s} ({P:>9,d} px): Numba104={nb_ms:7.2f} ms | CUDA-f64 k={f64_k:6.2f} tot={f64_t:6.2f} ms | CUDA-f32 k={f32_k:6.2f} tot={f32_t:6.2f} ms", flush=True)
    results["cw_kernels"] = cw_res

    # 4. Stock Gpufit vs Rewritten Gpufit-active v3 (A100 80GB, ESRSINGLE, Host & Device interfaces, LSE & MLE)
    print("\n--- Stock Gpufit vs Rewritten Gpufit-active v3 (A100 80GB, ESRSINGLE) ---", flush=True)
    stock_h, stock_d = make_gpufit_runners(LIB_STOCK)
    active_h, active_d = make_gpufit_runners(LIB_ACTIVE)

    gf_res = {}
    gf_configs = [
        ("loop13_96x96_w50", cube13.reshape(N, -1), 50.0),
        ("all13loops_119808_w50", pix_all.transpose(1, 0, 2, 3).reshape(N, -1), 50.0),
        ("tile4_384x384_w50", np.tile(cube13, (1, 4, 4)).reshape(N, -1), 50.0),
        ("tile8_768x768_w50", np.tile(cube13, (1, 8, 8)).reshape(N, -1), 50.0),
        ("qdm_1200x1920_w50", np.tile(cube13, (1, 13, 20))[:, :1200, :1920].reshape(N, -1), 50.0),
        ("loop13_96x96_full50pt", cube13.reshape(N, -1), None),
        ("qdm_1200x1920_full50pt", np.tile(cube13, (1, 13, 20))[:, :1200, :1920].reshape(N, -1), None),
    ]
    for label, spec_NP, hw in gf_configs:
        data, x_rel, p0, f_ref = prep_esrsingle_inputs(freqs, spec_NP, half_window=hw)
        P, npts = data.shape
        gf_res[label] = {"pixels": P, "n_points": npts}
        for est_name, est_id in [("LSE", EST_LSE), ("MLE", EST_MLE)]:
            reps = 5 if P <= 600_000 else 3
            psh, ssh, csh, itsh, tsh = stock_h(data, x_rel, p0, estimator_id=est_id, tol=1e-5, max_iter=200, repeats=reps)
            pah, sah, cah, itah, tah = active_h(data, x_rel, p0, estimator_id=est_id, tol=1e-5, max_iter=200, repeats=reps)
            psd, ssd, csd, itsd, tsd = stock_d(data, x_rel, p0, estimator_id=est_id, tol=1e-5, max_iter=200, repeats=reps)
            pad, sad, cad, itad, tad = active_d(data, x_rel, p0, estimator_id=est_id, tol=1e-5, max_iter=200, repeats=reps)
            bw_host = bool(
                np.array_equal(psh.view(np.uint32), pah.view(np.uint32))
                and np.array_equal(ssh, sah)
                and np.array_equal(csh.view(np.uint32), cah.view(np.uint32))
                and np.array_equal(itsh, itah)
            )
            bw_dev = bool(
                np.array_equal(psd.view(np.uint32), pad.view(np.uint32))
                and np.array_equal(ssd, sad)
                and np.array_equal(csd.view(np.uint32), cad.view(np.uint32))
                and np.array_equal(itsd, itad)
            )
            e = {
                "stock_host_s": min(tsh), "active_host_s": min(tah),
                "host_speedup": min(tsh) / min(tah),
                "stock_dev_s": min(tsd), "active_dev_s": min(tad),
                "dev_speedup": min(tsd) / min(tad),
                "bitwise_host": bw_host, "bitwise_dev": bw_dev,
                "n_converged": int(np.sum(sad == 0)),
                "iter_median": float(np.median(itad)),
                "iter_max": int(np.max(itad)),
            }
            if label == "loop13_96x96_w50":
                peak_gf = pad[:, 0].reshape(H, W) + f_ref
                fwhm_gf = (2.0 * np.abs(pad[:, 1])).reshape(H, W)
                depth_gf = (100.0 * pad[:, 2] / (1.0 + pad[:, 3])).reshape(H, W)
                e["max_abs_dpeak_vs_scipy_MHz"] = float(np.nanmax(np.abs(peak_gf - ref_maps["peak_MHz"])))
                e["median_abs_dpeak_vs_scipy_MHz"] = float(np.nanmedian(np.abs(peak_gf - ref_maps["peak_MHz"])))
                e["max_abs_dfwhm_vs_scipy_MHz"] = float(np.nanmax(np.abs(fwhm_gf - ref_maps["fwhm_MHz"])))
                e["max_abs_ddepth_vs_scipy_pct"] = float(np.nanmax(np.abs(depth_gf - ref_maps["depth_pct"])))
            gf_res[label][est_name] = e
            sd_ms = e["stock_dev_s"] * 1e3
            ad_ms = e["active_dev_s"] * 1e3
            sh_ms = e["stock_host_s"] * 1e3
            ah_ms = e["active_host_s"] * 1e3
            print(
                f"  {label:24s} {est_name} ({P:>9,d}x{npts}): "
                f"dev {sd_ms:7.2f} -> {ad_ms:6.2f} ms ({e['dev_speedup']:5.2f}x) | "
                f"host {sh_ms:7.2f} -> {ah_ms:6.2f} ms ({e['host_speedup']:5.2f}x) | "
                f"bw={bw_host}/{bw_dev} | iter={e['iter_median']:.0f}/{e['iter_max']}",
                flush=True,
            )
    results["gpufit_esrsingle"] = gf_res

    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(results, indent=2))
    print(f"\nSaved: {OUT_JSON}", flush=True)


if __name__ == "__main__":
    main()
