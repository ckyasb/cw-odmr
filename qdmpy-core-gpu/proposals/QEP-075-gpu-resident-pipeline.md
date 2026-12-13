# QEP-075 - GPU-Resident Load-to-Field Pipeline

| Field | Value |
|-------|-------|
| **Status** | Accepted (2026-12-02), implementation in progress |
| **Priority** | P1 |
| **Complexity** | M |
| **Depends on** | QEP-068 (fit backend seam), QEP-069 (torch backend: torch as a GPU dependency) |
| **Blocks** | Gpufit kernel work (active-set iteration, fused LM kernels) |
| **Author** | QDMpy Team |
| **Created** | 2026-12-02 |

---

## Motivation

With `backend='gpufit'` the GPU fit itself is a small part of a production run. Profile of
`qdmpy.load(...).fit_odmr(backend='gpufit')` on one 1200 x 1920 frame (2 polarities x 2
ranges x 51 frequencies = 9.2 M spectra), A100 80 GB, library defaults:

| Stage | Seconds | Where the time goes |
|---|---|---|
| read `.mat` | 28.0 | h5py inflating 57 600 gzip chunks on one thread (24.8 s) |
| preprocess | 14.2 | fluorescence correction 10.3 s (9.0 s picks a logged-only pixel) |
| initial guesses | 26.1 | `np.median` 19.6 s, 15.4 s of it in `_log_median_residual` (log only) |
| model auto-detection | 10.2 | `np.nanmedian` via `apply_along_axis` over 2.3 M pixels |
| backend fit | 10.0 | Gpufit 7.0 s (GPU kernels 6.6 s), rest host-side packing |
| B111 + Bxyz | 1.3 | NumPy FFTs |
| **total** | **90.4** | the GPU is busy for ~7 % of it |

Every stage except file I/O is data-parallel over pixels and fits in GPU memory
(the float64 stack is 3.8 GB), so the whole pipeline can run on the device.

## Goals

1. Run read, preprocessing, model detection, initial guesses, the fit, B111 and Bxyz on
   one CUDA device with the data resident there from decompression to the final maps.
2. Reproduce the CPU path: bitwise where the operation is order-independent (read,
   medians, top-3, half-power search, Gpufit), within float64 rounding elsewhere.
3. Return the same `QDMResult` the CPU path returns (B111 and MagneticMap pre-filled).

## Non-goals

- Changing any algorithm or default (fluorescence formula, guess estimators, constraints).
- Changing Gpufit's kernels (separate proposal).
- Folded fits, refit, frequency cutoffs, four-stack (QUAD) files: these keep the CPU path.

## Design

New subpackage `qdmpy.gpu`; nothing in the existing CPU path changes.

| Module | Replaces (CPU) | How |
|---|---|---|
| `matio` | `MatlabLoader` | HDF5 chunk index via `h5py` `chunk_iter`; raw chunk bytes read with threaded `preadv` into slots that 4-byte-align each Deflate payload; nvCOMP `nvcompBatchedDeflateDecompressAsync` inflates all 57 600 chunks in one call, each straight into its y-flipped place in the `(pol, frange, y, x, f)` tensor |
| `preprocess` | `Binning/Normalization/FluorescenceCorrectionProcessor` | NaN-skipping torch reductions in float64 |
| `stats` | `np.median`, `np.nanmedian` | sort-based, mean of the two middle values (torch's median takes the lower) |
| `guess` | `guess_model`, `ParameterGuesser` | one vectorised expression per numba kernel; peak counting still uses SciPy on the 4 median spectra |
| `fit` | `GpufitBackend` | `gpufit_constrained_cuda_interface` (already exported by Gpufit) via pyGpufit's ctypes handle: device pointers in, results in place |
| `field` | `FitResult._compute_b111`, `_reconstruct_bxyz` | `torch.fft`, complex128 |
| `pipeline` | `qdmpy.load` + `fit_odmr` + `b111` + `magnetic_map` | `run_gpu_pipeline(path, load=LoadRequest(...))`; LED/laser CSVs parsed on a worker thread meanwhile |

Numerical notes: PyTorch's CUDA division by a Python scalar multiplies by the reciprocal;
`qdmpy.gpu.ops.div` divides by a 0-dim device tensor so scalar divisions round like NumPy.
nvCOMP needs 4-byte-aligned inputs, hence the slot layout. When nvCOMP or the file layout is
unsupported, `matio` raises `DataLoadError` and the pipeline falls back to `MatlabLoader`.

## Alternatives Considered

- **Parallel CPU inflate (threads + zlib).** Simpler, no new dependency, but leaves the
  decompressed 3.8 GB to be copied to the GPU; kept as the fallback idea, not implemented.
- **Patch each CPU stage to accept torch tensors.** The processors and `FitManager` are
  built on xarray/NumPy; threading device tensors through them would touch most of the
  package. A separate subpackage keeps the CPU path untouched and the comparison clean.
- **Use the torch backend for the fit.** Possible, but the Gpufit MLE default is what the
  library ships; the device interface keeps results identical to `backend='gpufit'`.

## GUI Integration Requirements

- **Core API/data contract:** `qdmpy.gpu.pipeline.run_gpu_pipeline(path, load=LoadRequest(...),
  settings=..., reconstruct_bxyz_maps=True, device='cuda') -> GpuPipelineOutput`, where
  `LoadRequest` carries `qdmpy.load`'s bin_factor/model/pixel_spacing/normalize/
  fluorescence_correction with the same defaults, and the output has
  `.result: QDMResult` (same fields as the CPU path; `metadata['gpu_pipeline'] = True`) and
  `.timings: dict[str, float]`.
- **Settings/controls:** a "Run whole pipeline on GPU" toggle, enabled only when
  `torch.cuda.is_available()` and pyGpufit import; options it does not support (folded fit,
  refit, frequency cutoff) must disable the toggle rather than be silently ignored.
- **State/metadata:** per-stage timings for a progress/benchmark panel; `fit_backend`,
  `fit_estimator` as on CPU results.
- **Errors/progress:** `DataLoadError` from the GPU reader is logged and the pipeline falls
  back to `MatlabLoader`; out-of-memory surfaces as `torch.cuda.OutOfMemoryError`.
- **Acceptance checks:** the GUI renders B111/Bz from a GPU-pipeline `QDMResult` with no
  code path that distinguishes it from a CPU result.

## Testing Plan

`scripts/check_gpu_pipeline.py` compares each GPU stage with its CPU counterpart on the
same input (read bitwise; preprocessing max abs diff and float32 mismatches; same model;
guesses per parameter; Gpufit device vs host interface bitwise), and the end-to-end
result with an unmodified `fit_odmr(backend='gpufit')` run. Unit tests with synthetic
spectra for `stats`, `guess`, `field` follow once the design settles.

## Migration Plan

Additive. New optional dependency `nvidia-nvcomp-cu13` (GPU extra). No CPU path changes.

## Success Criteria

- End-to-end wall time on the reference frame at least 5x below the CPU path.
- Read bitwise identical; Gpufit device/host bitwise identical on identical inputs.
- Final centers equal to the CPU path's except where float64 rounding upstream changes a
  float32 input; any such difference reported, not hidden.

## Implementation Notes (2026-12-02)

Measured on Spherule_IRM1T (1200 x 1920, 9.216 M spectra), A100 80GB PCIe, warm run:

| Stage | CPU path (gpufit) | `qdmpy.gpu` |
|---|---|---|
| read | 28.0 s | 1.05 s (bitwise equal to `MatlabLoader`) |
| preprocess | 14.2 s | 0.05 s |
| model detection | 10.2 s | 0.18 s |
| initial guesses | 26.1 s | 0.49 s |
| Gpufit (device interface) | 7.0 s | 5.6 s with the stock library, 0.79 s with the Gpufit branch below |
| B111 + Bxyz | 1.3 s | 0.03 s |

End-to-end checks against `fit_odmr(backend='gpufit')`: centers bitwise equal for 99.9999 %
of values (largest difference 0.004 MHz), states equal everywhere; the few differences come
from float64 summation order in preprocessing flipping the last bit of 37 of 470 M float32
inputs.

**Gpufit.** With the rest of the pipeline on the GPU, Gpufit became 72 % of the run time.
The branch `feature/active-set-iterations` of the Gpufit fork (see its
`QDM_PERFORMANCE_NOTES.md`) iterates only unfinished fits, solves each 6 x 6 system in one
thread and fuses the ESR evaluation into one warp per fit. Its output is bitwise equal to
the stock library (and, unlike the stock library, deterministic), so `qdmpy.gpu` needs no
change: install the pygpufit wheel built from that branch.
