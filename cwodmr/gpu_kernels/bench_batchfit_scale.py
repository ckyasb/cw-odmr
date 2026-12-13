"""Time cw_batchfit on tiled real spectra of growing size.  usage: RAW backend dtype sizes(comma) [threads]"""
import sys, time
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import cw_batchfit, cw_core, cw_io  # noqa: E402
raw, backend, dt, sizes = sys.argv[1], sys.argv[2], sys.argv[3], [int(s) for s in sys.argv[4].split(",")]
threads = int(sys.argv[5]) if len(sys.argv) > 5 else 1
dtype = np.float64 if dt == "f64" else np.float32
ds = cw_io.load_dataset(raw)
freqs = cw_core.frequencies()
_, _, pix = cw_core.cumulative_per_pixel(ds.frames)
base = pix[-1]
ref = cw_batchfit.fit_batch(freqs, base, backend="numpy", dtype=np.float64)
for m in sizes:
    cube = np.tile(base, (1, m, m))
    if backend == "cupy":
        import cupy as cp
        cw_batchfit.fit_batch(freqs, base, backend=backend, dtype=dtype)  # warm-up (kernel compile)
        cp.cuda.Device().synchronize()
    t = time.perf_counter()
    maps = cw_batchfit.fit_batch(freqs, cube, backend=backend, dtype=dtype, threads=threads,
                                 chunk=min(1 << 20, cw_batchfit.default_chunk(cube[0].size, threads)))
    dtm = time.perf_counter() - t
    n = cube[0].size
    d = np.abs(maps["peak_MHz"][:96, :96] - ref["peak_MHz"]).max()
    print(f"{backend} {dt} {96*m}x{96*m} ({n} px): {dtm:.3f}s  {n/dtm:,.0f} px/s  ok {maps['ok'].sum()}/{n}  "
          f"max|Δpeak| vs numpy-f64 {d:.1e}", flush=True)
