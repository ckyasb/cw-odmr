"""Validate cw_batchfit against scipy (cw_fit.fit_live) on the real data.
usage: python validate_batchfit.py RAW_DIR SCIPY_NPZ_DIR backend dtype [threads]"""
import json, sys, time
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import cw_batchfit, cw_core, cw_io  # noqa: E402

raw, npz_dir, backend, dt = sys.argv[1], Path(sys.argv[2]), sys.argv[3], sys.argv[4]
threads = int(sys.argv[5]) if len(sys.argv) > 5 else 1
dtype = np.float64 if dt == "f64" else np.float32
ds = cw_io.load_dataset(raw)
freqs = cw_core.frequencies()
whole = cw_core.cumulative_whole_image(ds.frames)
ref = json.load(open(Path(__file__).resolve().parents[1] / "reference" / "reference_from_png.json"))["loops"]
# whole image: 13 spectra as a (N, 13) "image"
mw = cw_batchfit.fit_batch(freqs, whole.T.copy(), backend=backend, dtype=dtype)
n_exact = sum(round(float(mw[q][k]), 3) == ref[str(k + 1)][q] for k in range(13) for q in ("peak_MHz", "depth_pct", "fwhm_MHz"))
worst = max(abs(float(mw[q][k]) - ref[str(k + 1)][q]) for k in range(13) for q in ("peak_MHz", "depth_pct", "fwhm_MHz"))
print(f"[{backend} {dt}] whole-image: {n_exact}/39 exact after rounding, worst |diff| {worst:.5f}")
_, _, pix = cw_core.cumulative_per_pixel(ds.frames)
for k in (0, 12):
    lid = ds.loop_ids[k]
    ref_maps = np.load(npz_dir / f"pixel_fit_loop{lid:03d}.npz")
    t = time.perf_counter()
    maps = cw_batchfit.fit_batch(freqs, pix[k], backend=backend, dtype=dtype, threads=threads,
                                 chunk=cw_batchfit.default_chunk(pix[k][0].size, threads))
    dtm = time.perf_counter() - t
    both = maps["ok"] & ref_maps["ok"]
    stats = []
    for q in ("peak_MHz", "fwhm_MHz", "depth_pct"):
        d = np.abs(maps[q] - ref_maps[q])[both]
        stats.append(f"{q}: max {d.max():.2e} p99.9 {np.percentile(d, 99.9):.2e} n>1e-3 {(d > 1e-3).sum()}")
    print(f"  loop {lid}: {dtm:.3f}s  ok {maps['ok'].sum()}/{maps['ok'].size} (scipy {ref_maps['ok'].sum()})  "
          f"iters median {np.median(maps['n_iter']):.0f} max {maps['n_iter'].max():.0f}\n    " + "\n    ".join(stats))
