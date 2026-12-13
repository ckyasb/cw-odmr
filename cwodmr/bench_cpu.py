#!/usr/bin/env python
"""CPU-only baseline benchmark of the CW-ODMR pipeline (no GPU used anywhere).

Times each stage and the per-pixel Lorentz fit (96x96 pixels, one cumulative loop)
for several process counts; checks the fitted maps are bit-identical across
worker counts.

  OMP_NUM_THREADS=1 python bench_cpu.py --data RAW_DIR --out bench.json [--workers 1,8,32,104] [--repeat 3]
"""
from __future__ import annotations

import argparse
import json
import os
import platform
import socket
import subprocess
import time

import numpy as np

import cw_core
import cw_fit
import cw_io


def timeit(fn, repeat):
    ts, out = [], None
    for _ in range(repeat):
        t = time.perf_counter()
        out = fn()
        ts.append(time.perf_counter() - t)
    return out, ts


def cpu_model() -> str:
    try:
        for line in subprocess.run(["lscpu"], capture_output=True, text=True).stdout.splitlines():
            if line.startswith("Model name"):
                return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.processor()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--workers", default="1,2,4,8,16,32,64,104")
    ap.add_argument("--repeat", type=int, default=3)
    ap.add_argument("--loop-index", type=int, default=-1, help="which cumulative loop to fit (default last)")
    a = ap.parse_args()
    workers = [int(w) for w in a.workers.split(",")]

    res = dict(host=socket.gethostname(), cpu=cpu_model(), cpu_count=os.cpu_count(),
               loadavg_start=os.getloadavg(), omp_num_threads=os.environ.get("OMP_NUM_THREADS"),
               numpy=np.__version__, scipy=__import__("scipy").__version__, stages={}, pixel_fit={})

    ds, ts = timeit(lambda: cw_io.load_dataset(a.data), a.repeat)
    res["stages"]["load_1300_tiffs"] = ts
    freqs = cw_core.frequencies()
    whole, ts = timeit(lambda: cw_core.cumulative_whole_image(ds.frames), a.repeat)
    res["stages"]["whole_image_spectra_all_loops"] = ts
    _, ts = timeit(lambda: [cw_fit.fit_live(freqs, whole[k]) for k in range(len(whole))], a.repeat)
    res["stages"]["whole_image_fits_all_loops"] = ts
    (_, _, pix), ts = timeit(lambda: cw_core.cumulative_per_pixel(ds.frames), a.repeat)
    res["stages"]["per_pixel_spectra_all_loops"] = ts
    cube = pix[a.loop_index]
    n_pix = cube.shape[1] * cube.shape[2]

    ref_maps = None
    for w in workers:
        maps, ts = timeit(lambda: cw_fit.fit_pixels(freqs, cube, workers=w), a.repeat)
        if ref_maps is None:
            ref_maps = maps
        identical = all(np.array_equal(maps[k], ref_maps[k], equal_nan=True) for k in maps)
        best = min(ts)
        res["pixel_fit"][w] = dict(times_s=ts, best_s=best, pixels_per_s=n_pix / best,
                                   n_ok=int(maps["ok"].sum()), identical_to_first=identical)
        print(f"workers={w:4d}: best {best:7.3f}s  median {np.median(ts):7.3f}s  "
              f"{n_pix / best:9.0f} px/s  ok={maps['ok'].sum()}/{n_pix}  identical={identical}", flush=True)
    w1 = res["pixel_fit"].get(workers[0])
    for w, r in res["pixel_fit"].items():
        r["speedup_vs_first"] = w1["best_s"] / r["best_s"]
    res["loadavg_end"] = os.getloadavg()
    for k, v in res["stages"].items():
        print(f"{k:32s}: best {min(v):.4f}s")
    with open(a.out, "w") as f:
        json.dump(res, f, indent=1)


if __name__ == "__main__":
    main()
